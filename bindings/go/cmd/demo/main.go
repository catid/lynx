package main

import (
	"bytes"
	"fmt"
	"log"

	"github.com/catid/lynx/bindings/go/lynx"
)

func makeShard(seed, n int) []byte {
	out := make([]byte, n)
	for i := range out {
		out[i] = byte(((i * 73) ^ (seed * 131) ^ ((i >> 8) * 37)) + 19)
	}
	return out
}

func runDemo(label string, cfg lynx.Config, lost uint32) error {
	plan, err := lynx.NewPlan(cfg, lynx.ISAAuto)
	if err != nil {
		return err
	}
	defer plan.Close()

	info, err := plan.Info()
	if err != nil {
		return err
	}
	k, n, s := plan.DataShards(), plan.TotalShards(), plan.ShardBytes()
	shards := make([][]byte, n)
	for i := 0; i < n; i++ {
		if i < k {
			shards[i] = makeShard(i+1, s)
		} else {
			shards[i] = make([]byte, s)
		}
	}

	ws := lynx.NewWorkspace()
	defer ws.Close()
	if err := plan.Encode(shards[:k], shards[k:], ws); err != nil {
		return err
	}
	digest, err := plan.StripeDigest(shards[:k], 1, 1, ws)
	if err != nil {
		return err
	}
	if err := plan.Verify(shards, &lynx.StripeAuth{StripeID: 1, Generation: 1, ExpectedDigest: digest}, ws); err != nil {
		return err
	}

	sched, err := plan.PrepareRepair(lynx.RepairRequest{Unavailable: []uint32{lost}, Wanted: []uint32{lost}}, lynx.ExactReads())
	if err != nil {
		return err
	}
	defer sched.Close()
	io, err := sched.IoInfo()
	if err != nil {
		return err
	}
	recovered := [][]byte{make([]byte, s)}
	if err := sched.RepairShards(shards, recovered, ws); err != nil {
		return err
	}
	if !bytes.Equal(recovered[0], shards[lost]) {
		return fmt.Errorf("%s: recovered mismatch", label)
	}
	fullRS := uint64(k) * uint64(s)
	saved := 100.0 * (1.0 - float64(io.PhysicalBytes)/float64(fullRS))
	fmt.Printf("%-28s | n=%2d k=%2d alpha=%2d S=%5dB | helpers=%2d, read=%6dB vs RS=%6dB (%4.1f%% I/O saved) | PASS\n",
		label, n, k, info.Alpha, s, io.HelperCount, io.PhysicalBytes, fullRS, saved)
	return nil
}

func main() {
	fmt.Printf("Lynx Go demo (ABI 0x%08x, host ISA %s)\n", lynx.ABIVersion(), lynx.DetectedISA())
	cases := []struct {
		label string
		cfg   lynx.Config
	}{
		{"Clay101 Shared16 (10+4)", lynx.Clay4Config(10, 65536)},
		{"Cyc230 Flat-T16 (64+16)", lynx.Wide16Config(65536)},
		{"LRC300 MR-SumRank (12,2,2)", lynx.LrcMRConfig(12, 2, 2, 4096)},
		{"LRC311 MR2-GF8 (20,2,3)", lynx.LrcMR2Config(20, 3, 4096)},
		{"LRC312 MR3-GF8 (21,3,3)", lynx.LrcMR3Config(21, 3, 4096)},
	}
	for _, tc := range cases {
		if err := runDemo(tc.label, tc.cfg, 0); err != nil {
			log.Fatalf("%s: %v", tc.label, err)
		}
	}
}
