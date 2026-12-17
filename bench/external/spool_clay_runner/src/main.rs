use clay_codes::ClayCode;
use std::env;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::time::Instant;

const SCHEMA_VERSION: &str = "1.0.0";
const SECTOR_BYTES: u64 = 4096;
const MAX_TRANSFER_BYTES: u64 = 131072;

#[derive(Clone, Copy)]
struct GeomSpec {
    label: &'static str,
    variant: &'static str,
    k: usize,
    m: usize,
    d: usize,
}

#[derive(Clone, Copy, Default)]
struct HelperIo {
    helper_node: usize,
    logical_bytes: u64,
    sector_4k_bytes: u64,
    coalesced_bytes: u64,
    overread_bytes: u64,
    logical_runs: u32,
    extents_exact: u32,
    extents_coalesced: u32,
    nvme_split_cmds: u32,
}

fn compute_helper_io(helper_node: usize, sub_indices: &[usize], sub_len: u64) -> HelperIo {
    if sub_indices.is_empty() || sub_len == 0 {
        return HelperIo {
            helper_node,
            ..Default::default()
        };
    }
    let mut sorted = sub_indices.to_vec();
    sorted.sort_unstable();
    sorted.dedup();

    // Merge contiguous logical runs.
    let mut log_runs: Vec<(u64, u64)> = Vec::new();
    for idx in sorted {
        let off = (idx as u64) * sub_len;
        if let Some(last) = log_runs.last_mut() {
            if last.0 + last.1 == off {
                last.1 += sub_len;
                continue;
            }
        }
        log_runs.push((off, sub_len));
    }
    let logical_bytes: u64 = log_runs.iter().map(|r| r.1).sum();

    // Exact 4 KiB sector union.
    let mut sec_spans: Vec<(u64, u64)> = Vec::new();
    for &(off, len) in &log_runs {
        let s0 = (off / SECTOR_BYTES) * SECTOR_BYTES;
        let s1 = ((off + len + SECTOR_BYTES - 1) / SECTOR_BYTES) * SECTOR_BYTES;
        if let Some(last) = sec_spans.last_mut() {
            if s0 <= last.1 {
                if s1 > last.1 {
                    last.1 = s1;
                }
                continue;
            }
        }
        sec_spans.push((s0, s1));
    }
    let sector_4k_bytes: u64 = sec_spans.iter().map(|s| s.1 - s.0).sum();
    let overread_bytes = sector_4k_bytes.saturating_sub(logical_bytes);
    let extents_exact = sec_spans.len() as u32;
    let mut nvme_split_cmds: u32 = 0;
    for &(s0, s1) in &sec_spans {
        let span = s1 - s0;
        nvme_split_cmds += ((span + MAX_TRANSFER_BYTES - 1) / MAX_TRANSFER_BYTES) as u32;
    }

    HelperIo {
        helper_node,
        logical_bytes,
        sector_4k_bytes,
        coalesced_bytes: sector_4k_bytes,
        overread_bytes,
        logical_runs: log_runs.len() as u32,
        extents_exact,
        extents_coalesced: extents_exact,
        nvme_split_cmds,
    }
}

fn fill_payload(buf: &mut [u8], stream_tag: u64) {
    let mut st = 0x9E37_79B9_7F4A_7C15u64 ^ stream_tag.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    for chunk in buf.chunks_mut(8) {
        st ^= st >> 12;
        st ^= st << 25;
        st ^= st >> 27;
        let w = st.wrapping_mul(0x2545_F491_4F6C_DD1D).to_le_bytes();
        for (dst, &src) in chunk.iter_mut().zip(w.iter()) {
            *dst = src;
        }
    }
}

fn fnv1a_hex16(buf: &[u8]) -> String {
    let mut h: u64 = 0xCBF2_9CE4_8422_2325;
    for &b in buf {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01B3);
    }
    format!("{:016x}", h)
}

fn detect_isa_actual() -> &'static str {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512vl")
            && std::is_x86_feature_detected!("gfni")
        {
            return "AVX512_GFNI";
        }
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("gfni") {
            return "AVX2_GFNI";
        }
        if std::is_x86_feature_detected!("avx2") {
            return "AVX2";
        }
        if std::is_x86_feature_detected!("ssse3") {
            return "SSSE3";
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        return "NEON";
    }
    "SCALAR"
}

fn common_key_header() -> &'static str {
    "schema_version,run_id,cell_id,workload_block_id,observation_id,axis,\
geometry,k,n,r_total,r_global,l_local,\
s_requested_bytes,s_effective_bytes,s_allocated_bytes,\
codec_id,adapter_variant,profile_id,layout_id,wire_hash,\
field_id,field_bits,alpha,isa_requested,isa_actual,\
threads,cache_regime,seed,stream_id,repeat_run,rep_id,\
failure_mask,failure_class,target_node,target_group,\
evidence_kind,cpu_obs_table,cpu_obs_id,model_id,status,unsupported_reason"
}

fn format_common_key(
    run_id: &str,
    cell_id: &str,
    obs_id: &str,
    axis: u32,
    geom: &str,
    k: usize,
    n: usize,
    m: usize,
    s_req: u64,
    s_eff: u64,
    variant: &str,
    profile_id: &str,
    alpha: usize,
    isa_actual: &str,
    cache_regime: &str,
    fmask: &str,
    fclass: &str,
    target_node: Option<usize>,
    target_group: Option<usize>,
) -> String {
    let tn = target_node.map(|v| v.to_string()).unwrap_or_default();
    let tg = target_group.map(|v| v.to_string()).unwrap_or_default();
    format!(
        "{},{},{},blk_0,{},{},{},{},{},{},{},,{},{},{},ceph_clay,{},{},spool_clay,,GF256_TAPE,8,{},AUTO,{},1,{},987,1,0,0,{},{},{},{},MEASURED,,,,,OK,",
        SCHEMA_VERSION,
        run_id,
        cell_id,
        obs_id,
        axis,
        geom,
        k,
        n,
        m,
        m,
        s_req,
        s_eff,
        s_eff,
        variant,
        profile_id,
        alpha,
        isa_actual,
        cache_regime,
        fmask,
        fclass,
        tn,
        tg
    )
}

fn median_ns(samples: &mut [u64]) -> u64 {
    samples.sort_unstable();
    samples[samples.len() / 2]
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut smoke = false;
    let mut run_id = String::from("spool_clay_simd");
    let mut out_ax1 = String::new();
    let mut out_ax2 = String::new();
    let mut out_ax5 = String::new();

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--smoke" => smoke = true,
            "--run-id" if i + 1 < args.len() => {
                i += 1;
                run_id = args[i].clone();
            }
            "--out-axis1" if i + 1 < args.len() => {
                i += 1;
                out_ax1 = args[i].clone();
            }
            "--out-axis2" if i + 1 < args.len() => {
                i += 1;
                out_ax2 = args[i].clone();
            }
            "--out-axis5" if i + 1 < args.len() => {
                i += 1;
                out_ax5 = args[i].clone();
            }
            other => {
                eprintln!("[spool_clay_runner] Unknown arg: {}", other);
                std::process::exit(2);
            }
        }
        i += 1;
    }

    let mut w1 = if !out_ax1.is_empty() {
        let mut bw = BufWriter::new(File::create(&out_ax1).expect("create axis1"));
        writeln!(
            bw,
            "{},helper_node,sector_bytes,base_offset_bytes,max_gap_bytes,max_transfer_bytes,\
logical_bytes,sector_4k_bytes,coalesced_bytes,overread_bytes,net_trimmed_bytes,net_raw_bytes,\
logical_runs,extents_exact,extents_coalesced,nvme_split_cmds",
            common_key_header()
        )
        .unwrap();
        Some(bw)
    } else {
        None
    };

    let mut w2 = if !out_ax2.is_empty() {
        let mut bw = BufWriter::new(File::create(&out_ax2).expect("create axis2"));
        writeln!(
            bw,
            "{},operation,plan_mode,pool_stripes,distinct_accessed_bytes,\
plan_create_ns,sched_create_ns,gather_ns,exec_ns,commit_ns,total_cpu_ns,\
output_bytes,verify_kat_passed,sector_bytes,queue_depth,transfer_cap_bytes,\
model_disk_us,model_net_star_us,model_wall_serial_us,model_wall_pipe_us,\
model_ppr_state_bytes,model_wall_ppr_us,direct_io_measured_us",
            common_key_header()
        )
        .unwrap();
        Some(bw)
    } else {
        None
    };

    let mut w5 = if !out_ax5.is_empty() {
        let mut bw = BufWriter::new(File::create(&out_ax5).expect("create axis5"));
        writeln!(
            bw,
            "{},operation,plan_mode,pool_stripes,distinct_accessed_bytes,\
plan_create_ns,encode_ns,verify_witness_ns,\
plan_bytes,concurrent_sched_bytes,worker_workspace_bytes,total_live_bytes_all_workers,\
alloc_control_count,hot_path_alloc_count,hot_path_mmap_sbrk_count,\
hot_path_alloc_peak_bytes,hot_path_retained_bytes,kat_sha256_prefix",
            common_key_header()
        )
        .unwrap();
        Some(bw)
    } else {
        None
    };

    let specs = [
        GeomSpec { label: "10+4", variant: "spool_clay_msr", k: 10, m: 4, d: 13 },
        GeomSpec { label: "16+4", variant: "spool_clay_msr", k: 16, m: 4, d: 19 },
        GeomSpec { label: "20+4", variant: "spool_clay_msr", k: 20, m: 4, d: 23 },
        GeomSpec { label: "10+6", variant: "spool_clay_msr", k: 10, m: 6, d: 15 },
        GeomSpec { label: "10+6", variant: "spool_clay_q4",  k: 10, m: 6, d: 13 },
    ];
    let s_tiers: &[u64] = if smoke {
        &[262_144]
    } else {
        &[262_144, 1_048_576]
    };

    let isa_actual = detect_isa_actual();
    let cache_regime = if smoke { "smoke_unwarmed" } else { "warm_cache" };
    let mut obs1: u64 = 0;
    let mut obs2: u64 = 0;
    let mut obs5: u64 = 0;
    let mut verified_repairs: usize = 0;

    for sp in &specs {
        let t_plan0 = Instant::now();
        let clay = ClayCode::new(sp.k, sp.m, sp.d).expect("ClayCode::new");
        let plan_ns = t_plan0.elapsed().as_nanos() as u64;
        let alpha = clay.sub_chunk_no;
        let prof_id = format!("d{}_q{}_a{}", sp.d, clay.q, alpha);

        for &s_req in s_tiers {
            // Skip 20+4 alpha=4096 below 256 KiB so sub-chunk stays >= 64 B.
            let align = (alpha as u64) * 64;
            let s_target = ((s_req + align - 1) / align) * align;
            let raw_data_len = sp.k * (s_target as usize);
            let mut data = vec![0u8; raw_data_len];
            fill_payload(&mut data, ((sp.k as u64) << 16) ^ ((sp.m as u64) << 8) ^ (sp.d as u64));

            let chunk_bytes = clay.chunk_size(data.len());
            let s_eff = chunk_bytes as u64;
            let sub_len = (chunk_bytes / alpha) as u64;
            let mut chunks: Vec<Vec<u8>> = (0..clay.n).map(|_| vec![0u8; chunk_bytes]).collect();

            let reps = if smoke { 1 } else { 5 };
            if !smoke {
                let mut refs: Vec<&mut [u8]> = chunks.iter_mut().map(|c| c.as_mut_slice()).collect();
                clay.encode_into(&data, &mut refs).expect("encode_into warmup");
            }
            let mut enc_samples = Vec::with_capacity(reps);
            for _ in 0..reps {
                let mut refs: Vec<&mut [u8]> = chunks.iter_mut().map(|c| c.as_mut_slice()).collect();
                let t0 = Instant::now();
                clay.encode_into(&data, &mut refs).expect("encode_into");
                enc_samples.push(t0.elapsed().as_nanos() as u64);
            }
            let enc_ns = median_ns(&mut enc_samples);
            let kat_hex = fnv1a_hex16(&chunks[sp.k]);
            let cell_id = format!("{}_s{}", sp.label, s_req);

            if let Some(bw) = w5.as_mut() {
                obs5 += 1;
                let ck = format_common_key(
                    &run_id,
                    &cell_id,
                    &format!("ax5_spool_{}", obs5),
                    5,
                    sp.label,
                    sp.k,
                    clay.n,
                    sp.m,
                    s_req,
                    s_eff,
                    sp.variant,
                    &prof_id,
                    alpha,
                    isa_actual,
                    cache_regime,
                    "0",
                    "encode",
                    None,
                    None,
                );
                writeln!(
                    bw,
                    "{},encode,warm_plan,1,{},{},{},0,0,0,0,{},,,,,,{}",
                    ck,
                    (clay.n as u64) * s_eff,
                    plan_ns,
                    enc_ns,
                    (clay.n as u64) * s_eff,
                    kat_hex
                )
                .unwrap();
            }

            // Full m-erasure MDS decode check (erase nodes 0..m).
            {
                let mut row_opts: Vec<Option<&[u8]>> = chunks.iter().map(|c| Some(c.as_slice())).collect();
                for e_idx in 0..sp.m {
                    row_opts[e_idx] = None;
                }
                let dec = clay.decode_rows(&row_opts).expect("decode_rows full-m");
                assert_eq!(&dec[..data.len()], &data[..], "full-m decode mismatch on {}", sp.label);
            }

            // Single-node repair I/O sweep across all n nodes + timed repair verification.
            let mut sum_log_shards = 0.0f64;
            let mut sum_p4k_shards = 0.0f64;
            let mut rep0_gather_ns: u64 = 0;
            let mut rep0_exec_ns: u64 = 0;

            for target in 0..clay.n {
                let avail: Vec<usize> = (0..clay.n).filter(|&x| x != target).collect();
                let t_sched0 = Instant::now();
                let plan = clay.plan_repair(target, &avail).expect("plan_repair");
                let sched_ns = t_sched0.elapsed().as_nanos() as u64;

                let mut tot_log: u64 = 0;
                let mut tot_p4k: u64 = 0;
                let mut helpers_io = Vec::with_capacity(plan.len());
                for (h_node, subs) in &plan {
                    let hio = compute_helper_io(*h_node, subs, sub_len);
                    tot_log += hio.logical_bytes;
                    tot_p4k += hio.sector_4k_bytes;
                    helpers_io.push(hio);
                }
                sum_log_shards += (tot_log as f64) / (s_eff as f64);
                sum_p4k_shards += (tot_p4k as f64) / (s_eff as f64);

                let fmask = format!("0x{:x}", 1u64 << target);
                let g_star = target / clay.q;
                if let Some(bw) = w1.as_mut() {
                    for hio in &helpers_io {
                        obs1 += 1;
                        let ck = format_common_key(
                            &run_id,
                            &cell_id,
                            &format!("ax1_spool_{}", obs1),
                            1,
                            sp.label,
                            sp.k,
                            clay.n,
                            sp.m,
                            s_req,
                            s_eff,
                            sp.variant,
                            &prof_id,
                            alpha,
                            isa_actual,
                            "io_geometry",
                            &fmask,
                            "single",
                            Some(target),
                            Some(g_star),
                        );
                        writeln!(
                            bw,
                            "{},{},4096,0,0,131072,{},{},{},{},{},{},{},{},{},{}",
                            ck,
                            hio.helper_node,
                            hio.logical_bytes,
                            hio.sector_4k_bytes,
                            hio.coalesced_bytes,
                            hio.overread_bytes,
                            hio.logical_bytes,
                            hio.logical_bytes,
                            hio.logical_runs,
                            hio.extents_exact,
                            hio.extents_coalesced,
                            hio.nvme_split_cmds
                        )
                        .unwrap();
                    }
                }

                // Run bit-exact repair on target 0 and one representative per section.
                let do_verify = (!smoke && target == 0) || (target % clay.q == 0);
                if do_verify {
                    let r_reps = if !smoke && target == 0 { 5 } else { 1 };
                    let mut gathered: Vec<Vec<u8>> = vec![Vec::new(); clay.n];

                    let t_g0 = Instant::now();
                    for (h_node, subs) in &plan {
                        let mut buf = Vec::with_capacity(subs.len() * (sub_len as usize));
                        for &s_idx in subs {
                            let off = s_idx * (sub_len as usize);
                            buf.extend_from_slice(&chunks[*h_node][off..off + (sub_len as usize)]);
                        }
                        gathered[*h_node] = buf;
                    }
                    let gather_ns = t_g0.elapsed().as_nanos() as u64;

                    let helper_opts: Vec<Option<&[u8]>> = (0..clay.n)
                        .map(|idx| {
                            if gathered[idx].is_empty() {
                                None
                            } else {
                                Some(gathered[idx].as_slice())
                            }
                        })
                        .collect();

                    if !smoke && target == 0 {
                        let warm_rec = clay
                            .repair(target, &plan, &helper_opts, chunk_bytes)
                            .expect("repair warmup");
                        assert_eq!(warm_rec, chunks[target]);
                    }

                    let mut exec_samples = Vec::with_capacity(r_reps);
                    let mut last_rec = Vec::new();
                    for _ in 0..r_reps {
                        let t_r0 = Instant::now();
                        last_rec = clay
                            .repair(target, &plan, &helper_opts, chunk_bytes)
                            .expect("repair");
                        exec_samples.push(t_r0.elapsed().as_nanos() as u64);
                    }
                    assert_eq!(last_rec, chunks[target], "repair mismatch on {} target {}", sp.label, target);
                    verified_repairs += 1;

                    if target == 0 {
                        rep0_gather_ns = gather_ns;
                        rep0_exec_ns = median_ns(&mut exec_samples);
                        let tot_ns = rep0_gather_ns + rep0_exec_ns;
                        if let Some(bw) = w2.as_mut() {
                            obs2 += 1;
                            let ck = format_common_key(
                                &run_id,
                                &cell_id,
                                &format!("ax2_spool_{}", obs2),
                                2,
                                sp.label,
                                sp.k,
                                clay.n,
                                sp.m,
                                s_req,
                                s_eff,
                                sp.variant,
                                &prof_id,
                                alpha,
                                isa_actual,
                                cache_regime,
                                "0x1",
                                "single",
                                Some(0),
                                Some(0),
                            );
                            writeln!(
                                bw,
                                "{},repair_single,warm_plan,1,{},{},{},{},{},0,{},{},1,4096,8,131072,,,,,,,",
                                ck,
                                tot_log + s_eff,
                                plan_ns,
                                sched_ns,
                                rep0_gather_ns,
                                rep0_exec_ns,
                                tot_ns,
                                s_eff
                            )
                            .unwrap();
                        }
                    }
                }
            }

            let mean_log = sum_log_shards / (clay.n as f64);
            let mean_p4k = sum_p4k_shards / (clay.n as f64);
            let enc_gbs = ((clay.n as f64) * (s_eff as f64)) / (enc_ns.max(1) as f64);
            let rep_exec_gbs = (s_eff as f64) / (rep0_exec_ns.max(1) as f64);
            let rep_tot_gbs = (s_eff as f64) / ((rep0_gather_ns + rep0_exec_ns).max(1) as f64);
            println!(
                "[spool_clay_runner] geom={:<4} var={:<15} alpha={:<4} S={:<7} isa={:<11} log={:.3}S phys4k={:.3}S enc={:.2} GB/s rep_exec={:.2} GB/s (incl_gather={:.2} GB/s)",
                sp.label,
                sp.variant,
                alpha,
                s_eff,
                isa_actual,
                mean_log,
                mean_p4k,
                enc_gbs,
                rep_exec_gbs,
                rep_tot_gbs
            );
        }
    }

    if let Some(mut bw) = w1 {
        bw.flush().unwrap();
    }
    if let Some(mut bw) = w2 {
        bw.flush().unwrap();
    }
    if let Some(mut bw) = w5 {
        bw.flush().unwrap();
    }
    println!("[spool_clay_runner] PASS isa={} verified_repairs={}", isa_actual, verified_repairs);
}
