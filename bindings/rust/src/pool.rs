//! Persistent workers. Only dispatches sharing a pool contend for the receiver.
use crate::{sys, Error, Result};
use std::ffi::c_void;
use std::sync::{mpsc, Mutex};
use std::thread::{self, JoinHandle};

#[derive(Clone, Copy)]
struct Job {
    task: sys::LynxTaskFn,
    arg: *mut c_void,
    count: usize,
    workers: u32,
}

// SAFETY: Lynx permits concurrent access by disjoint task ranges. dispatch
// waits for every submitted task before returning the borrowed C argument.
unsafe impl Send for Job {}

impl Job {
    fn run(self, id: u32) {
        let (n, i) = (self.workers as usize, id as usize);
        if n == 0 || i >= n || self.count == 0 {
            return;
        }
        let (chunk, extra) = (self.count / n, self.count % n);
        let begin = i * chunk + i.min(extra);
        let end = begin + chunk + usize::from(i < extra);
        if end > begin {
            if let Some(task) = self.task {
                unsafe { task(self.arg, id, begin, end) }
            }
        }
    }
}

pub(crate) struct Pool {
    senders: Vec<mpsc::SyncSender<Job>>,
    threads: Vec<JoinHandle<()>>,
    done: Mutex<mpsc::Receiver<()>>,
}

impl Pool {
    pub(crate) fn new(workers: u32) -> Result<Self> {
        let (tx, rx) = mpsc::sync_channel(workers.max(1) as usize);
        let mut pool = Self {
            senders: Vec::new(),
            threads: Vec::new(),
            done: Mutex::new(rx),
        };
        for id in 1..workers {
            let (submit, jobs) = mpsc::sync_channel::<Job>(1);
            let finished = tx.clone();
            let handle = thread::Builder::new()
                .spawn(move || {
                    while let Ok(job) = jobs.recv() {
                        job.run(id);
                        if finished.send(()).is_err() {
                            break;
                        }
                    }
                })
                .map_err(|_| Error {
                    code: sys::LYNX_OUT_OF_MEMORY,
                })?;
            pool.senders.push(submit);
            pool.threads.push(handle);
        }
        Ok(pool)
    }

    pub(crate) fn bind(&self, exec: &mut sys::lynx_exec_t) {
        exec.parallel_for = Some(dispatch);
        exec.ctx = std::ptr::from_ref(self).cast_mut().cast();
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.senders.clear();
        for handle in self.threads.drain(..) {
            let _ = handle.join();
        }
    }
}

pub(crate) unsafe extern "C" fn dispatch(
    ctx: *mut c_void,
    workers: u32,
    count: usize,
    task: sys::LynxTaskFn,
    arg: *mut c_void,
) {
    let Some(task_fn) = task else {
        return;
    };
    if count == 0 {
        return;
    }
    if ctx.is_null() || workers <= 1 || count <= 1 {
        unsafe { task_fn(arg, 0, 0, count) };
        return;
    }
    // Pool is borrowed from the plan for the whole synchronous C call.
    let pool = unsafe { &*ctx.cast::<Pool>() };
    let max_workers = pool.senders.len().saturating_add(1);
    let eff = (workers as usize).min(max_workers).min(count);
    if eff <= 1 {
        unsafe { task_fn(arg, 0, 0, count) };
        return;
    }
    let done = pool.done.lock().unwrap_or_else(|e| e.into_inner());
    let job = Job {
        task,
        arg,
        count,
        workers: eff as u32,
    };
    let mut pending = 0usize;
    for (idx, submit) in pool.senders.iter().take(eff - 1).enumerate() {
        if submit.send(job).is_ok() {
            pending += 1;
        } else {
            job.run(idx as u32 + 1);
        }
    }
    job.run(0);
    for _ in 0..pending {
        if done.recv().is_err() {
            std::process::abort();
        }
    }
}
