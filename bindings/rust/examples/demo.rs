use purrfec_lynx::{
    abi_version, detected_isa, Config, Isa, Plan, ReadPolicy, RepairRequest, StripeAuth, Workspace,
};

fn make_shard(seed: usize, len: usize) -> Vec<u8> {
    (0..len)
        .map(|i| (((i * 73) ^ (seed * 131) ^ ((i >> 8) * 37)) + 19) as u8)
        .collect()
}

fn demo_profile(label: &str, cfg: Config, lost: u32) -> purrfec_lynx::Result<()> {
    let plan = Plan::new(&cfg, Isa::Auto)?;
    let info = plan.info()?;
    let k = plan.data_shards();
    let n = plan.total_shards();
    let s = plan.shard_bytes();

    let mut shards: Vec<Vec<u8>> = (0..n)
        .map(|i| {
            if i < k {
                make_shard(i + 1, s)
            } else {
                vec![0u8; s]
            }
        })
        .collect();
    let mut ws = Workspace::new();
    {
        let (data, parity) = shards.split_at_mut(k);
        plan.encode(data, parity, &mut ws)?;
    }

    let digest = plan.stripe_digest(&shards[..k], 1, 1, &mut ws)?;
    plan.verify(
        &shards,
        Some(StripeAuth {
            stripe_id: 1,
            generation: 1,
            expected_digest: digest,
        }),
        &mut ws,
    )?;

    let sched = plan.prepare_repair(&RepairRequest::new(&[lost], &[lost])?, ReadPolicy::Exact)?;
    let io = sched.io_info();
    let mut recovered = vec![vec![0u8; s]];
    sched.repair_shards(&shards, &mut recovered, &mut ws)?;
    assert_eq!(recovered[0], shards[lost as usize]);

    let full_rs_bytes = (k as u64) * (s as u64);
    let savings_pct = 100.0 * (1.0 - (io.physical_bytes as f64) / (full_rs_bytes as f64));
    println!(
        "{label:28} | n={n:2} k={k:2} alpha={:2} S={s}B | repair helpers={:2}, read={:6}B vs RS={:6}B ({savings_pct:4.1}% I/O saved) | PASS",
        info.alpha, io.helper_count, io.physical_bytes, full_rs_bytes
    );
    Ok(())
}

fn main() -> purrfec_lynx::Result<()> {
    println!(
        "Lynx Rust demo (ABI 0x{:08x}, host ISA {:?})",
        abi_version(),
        detected_isa()
    );
    demo_profile("Clay101 Shared16 (10+4)", Config::clay4(10, 65536), 0)?;
    demo_profile("Cyc230 Flat-T16 (64+16)", Config::wide16(65536), 0)?;
    demo_profile(
        "LRC300 MR-SumRank (12,2,2)",
        Config::lrc_mr(12, 2, 2, 4096),
        0,
    )?;
    demo_profile(
        "LRC311 MR2-GF8 (20,2,3)",
        Config::lrc_mr2(20, 3, 4096),
        0,
    )?;
    demo_profile(
        "LRC312 MR3-GF8 (21,3,3)",
        Config::lrc_mr3(21, 3, 4096),
        0,
    )?;
    Ok(())
}
