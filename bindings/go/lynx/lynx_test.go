package lynx_test

import (
	"bytes"
	"encoding/hex"
	"errors"
	"slices"
	"sync"
	"testing"

	"github.com/catid/lynx/bindings/go/lynx"
)

func makePattern(seed, n int) []byte {
	out := make([]byte, n)
	for i := range out {
		out[i] = byte(((i * 73) ^ (seed * 131) ^ ((i >> 8) * 37)) + 19)
	}
	return out
}

func runWinnerSuite(t *testing.T, name string, cfg lynx.Config, singleLost uint32, multiLost []uint32, corruptNode int) {
	t.Helper()
	plan, err := lynx.NewPlan(cfg, lynx.ISAAuto)
	if err != nil {
		t.Fatalf("%s: NewPlan: %v", name, err)
	}
	defer func() {
		if err := plan.Close(); err != nil {
			t.Fatalf("%s: Plan.Close: %v", name, err)
		}
	}()

	info, err := plan.Info()
	if err != nil {
		t.Fatalf("%s: Info: %v", name, err)
	}

	// Wire descriptor round-trip via InspectWire + NewPlanFromWire.
	inspected, err := lynx.InspectWire(info.Wire)
	if err != nil {
		t.Fatalf("%s: InspectWire: %v", name, err)
	}
	if inspected.K != cfg.K || inspected.R != cfg.R || inspected.L != cfg.L || inspected.ShardBytes != cfg.ShardBytes {
		t.Fatalf("%s: InspectWire mismatch: got %+v want %+v", name, inspected, cfg)
	}
	wirePlan, err := lynx.NewPlanFromWire(info.Wire, lynx.ISAAuto)
	if err != nil {
		t.Fatalf("%s: NewPlanFromWire: %v", name, err)
	}
	wireInfo, err := wirePlan.Info()
	if err != nil || wireInfo.WireHash != info.WireHash {
		t.Fatalf("%s: wirePlan.Info mismatch: err=%v", name, err)
	}
	if err := wirePlan.Close(); err != nil {
		t.Fatalf("%s: wirePlan.Close: %v", name, err)
	}

	k := plan.DataShards()
	n := plan.TotalShards()
	s := plan.ShardBytes()
	shards := make([][]byte, n)
	for i := 0; i < n; i++ {
		if i < k {
			shards[i] = makePattern(i+1, s)
		} else {
			shards[i] = make([]byte, s)
		}
	}

	ws := lynx.NewWorkspace()
	defer ws.Close()

	if err := plan.Encode(shards[:k], shards[k:], ws); err != nil {
		t.Fatalf("%s: Encode: %v", name, err)
	}
	digest, err := plan.StripeDigest(shards[:k], 42, 7, ws)
	if err != nil {
		t.Fatalf("%s: StripeDigest: %v", name, err)
	}
	auth := &lynx.StripeAuth{StripeID: 42, Generation: 7, ExpectedDigest: digest}
	if err := plan.Verify(shards, auth, ws); err != nil {
		t.Fatalf("%s: Verify: %v", name, err)
	}

	// 1. Sub-K minimum-I/O single-node repair (both slice-planned and lynx_repair_flat!).
	sched, err := plan.PrepareRepair(lynx.RepairRequest{Unavailable: []uint32{singleLost}, Wanted: []uint32{singleLost}}, lynx.ExactReads())
	if err != nil {
		t.Fatalf("%s: PlanRepair single: %v", name, err)
	}
	// Verify parent Plan.Close() is blocked while schedule is open.
	if err := plan.Close(); err == nil {
		t.Fatalf("%s: expected Plan.Close() to fail while schedule open", name)
	}
	ioInfo, err := sched.IoInfo()
	if err != nil {
		t.Fatalf("%s: IoInfo: %v", name, err)
	}
	fullRS := uint64(k) * uint64(s)
	physCap := fullRS
	if s < 16384 && cfg.L == 0 {
		ceil4K := (uint64(s) + 4095) & ^uint64(4095)
		physCap = uint64(n-1)*ceil4K + 1
	}
	if ioInfo.LogicalBytes >= fullRS || ioInfo.PhysicalBytes >= physCap {
		t.Fatalf("%s: expected sub-K repair I/O, got logical=%d physical=%d vs K*S=%d (cap=%d)",
			name, ioInfo.LogicalBytes, ioInfo.PhysicalBytes, fullRS, physCap)
	}

	outSingle := [][]byte{bytes.Repeat([]byte{0xCC}, s)}
	if err := sched.RepairShards(shards, outSingle, ws); err != nil {
		t.Fatalf("%s: RepairShards single: %v", name, err)
	}
	if !bytes.Equal(outSingle[0], shards[singleLost]) {
		t.Fatalf("%s: single repair payload mismatch", name)
	}

	// Flat single-buffer repair via lynx_repair_flat.
	var flatSrc []byte
	inPcs := make([]lynx.Piece, len(ioInfo.Sources))
	for i, src := range ioInfo.Sources {
		bufOff := uint64(len(flatSrc))
		sh := shards[src.Node]
		end := src.Off + src.Len
		if end <= uint64(len(sh)) {
			flatSrc = append(flatSrc, sh[src.Off:end]...)
		} else {
			pad := make([]byte, src.Len)
			copy(pad, sh[src.Off:])
			flatSrc = append(flatSrc, pad...)
		}
		inPcs[i] = lynx.Piece{Slot: uint32(i), Buffer: 0, SlotOff: 0, BufferOff: bufOff, Len: src.Len}
	}
	flatDst := bytes.Repeat([]byte{0x55}, s)
	outPcs := []lynx.Piece{{Slot: 0, Buffer: 0, SlotOff: 0, BufferOff: 0, Len: uint64(s)}}
	if err := sched.RepairFlat(flatSrc, inPcs, flatDst, outPcs, ws); err != nil {
		t.Fatalf("%s: RepairFlat: %v", name, err)
	}
	if !bytes.Equal(flatDst, shards[singleLost]) {
		t.Fatalf("%s: RepairFlat payload mismatch", name)
	}
	if err := sched.Close(); err != nil {
		t.Fatalf("%s: sched.Close: %v", name, err)
	}

	// 2. Multi-node repair check.
	schedM, err := plan.PrepareRepair(lynx.RepairRequest{Unavailable: multiLost, Wanted: multiLost}, lynx.ExactReads())
	if err != nil {
		t.Fatalf("%s: PlanRepair multi: %v", name, err)
	}
	outMulti := make([][]byte, len(multiLost))
	for i := range outMulti {
		outMulti[i] = bytes.Repeat([]byte{0xAA}, s)
	}
	if err := schedM.RepairShards(shards, outMulti, ws); err != nil {
		t.Fatalf("%s: RepairShards multi: %v", name, err)
	}
	for i, node := range multiLost {
		if !bytes.Equal(outMulti[i], shards[node]) {
			t.Fatalf("%s: multi repair mismatch at node %d", name, node)
		}
	}
	if err := schedM.Close(); err != nil {
		t.Fatalf("%s: schedM.Close: %v", name, err)
	}

	// 3. 1-bit silent corruption locate + transactional heal when LYNX_CAP_BDD supported.
	if corruptNode >= 0 && (info.Caps&lynx.CapBDD) != 0 {
		corrupted := make([][]byte, n)
		for i := range shards {
			corrupted[i] = append([]byte(nil), shards[i]...)
		}
		corrupted[corruptNode][77] ^= 0x80
		if err := plan.Verify(corrupted, auth, ws); err == nil {
			t.Fatalf("%s: Verify unexpectedly succeeded on corrupted stripe", name)
		}
		loc, err := plan.Locate(lynx.EcBoundedDistance, nil, lynx.MaxRadius, corrupted, auth, ws)
		if err != nil {
			t.Fatalf("%s: Locate: %v", name, err)
		}
		if loc.Errors != 1 || !loc.ErrorNodes.Contains(uint32(corruptNode)) || !loc.Authenticated {
			t.Fatalf("%s: Locate report unexpected: %+v", name, loc)
		}
		cor, err := plan.CorrectErrors(lynx.EcBoundedDistance, nil, lynx.MaxRadius, corrupted, auth, ws)
		if err != nil {
			t.Fatalf("%s: Correct: %v", name, err)
		}
		if cor.Errors != 1 || !cor.ErrorNodes.Contains(uint32(corruptNode)) {
			t.Fatalf("%s: Correct report unexpected: %+v", name, cor)
		}
		for i := range shards {
			if !bytes.Equal(corrupted[i], shards[i]) {
				t.Fatalf("%s: healed shard %d mismatch", name, i)
			}
		}
	}
}

func TestStripeV2Vector(t *testing.T) {
	plan, err := lynx.NewPlan(lynx.Clay4Config(6, 1024), lynx.ISAAuto)
	if err != nil {
		t.Fatal(err)
	}
	defer plan.Close()
	ws := lynx.NewWorkspace()
	defer ws.Close()
	data := make([][]byte, 6)
	for i := range data {
		data[i] = bytes.Repeat([]byte{byte(i)}, 1024)
	}
	got, err := plan.StripeDigest(data, 42, 7, ws)
	if err != nil {
		t.Fatal(err)
	}
	const want = "d22542798fb20b8f3f992368a3cdb8cdd41a9be59cab5f331ca52727c01901f2"
	if hex.EncodeToString(got[:]) != want {
		t.Fatalf("V2 stripe digest = %x, want %s", got, want)
	}
	if lynx.HelperAndTargetSha256 != 3 {
		t.Fatal("unexpected helper and target scheme")
	}
}

func TestABIAndHelpers(t *testing.T) {
	if got := lynx.ABIVersion(); got != lynx.ABIVersionExpected {
		t.Fatalf("ABIVersion = 0x%08x, want 0x%08x", got, lynx.ABIVersionExpected)
	}
	if lynx.DetectedISA() == lynx.ISAAuto {
		t.Fatal("DetectedISA returned ISAAuto")
	}

	a := makePattern(11, 4096)
	b := makePattern(29, 4096)
	diff := make([]byte, 4096)
	if err := lynx.XORDiff(a, b, diff); err != nil {
		t.Fatalf("XORDiff: %v", err)
	}
	for i := range diff {
		if diff[i] != a[i]^b[i] {
			t.Fatalf("XORDiff mismatch at %d", i)
		}
	}

	// Closed-handle safety.
	var nilPlan *lynx.Plan
	if _, err := nilPlan.Info(); !errors.Is(err, lynx.ErrClosed) {
		t.Fatalf("nil Plan.Info err = %v, want ErrClosed", err)
	}
}

func TestWinnerClay101Shared16(t *testing.T) {
	runWinnerSuite(t, "Clay101 Shared16 10+4", lynx.Clay4Config(10, 65536), 0, []uint32{0, 3, 7, 12}, 2)
}

func TestWinnerShared16R6(t *testing.T) {
	runWinnerSuite(t, "Shared16-r6 10+6", lynx.Shared6Config(10, 65536), 12, []uint32{3, 6, 7, 10, 12, 13}, 2)
}

func TestNon4KShardBytesR6(t *testing.T) {
	for _, sb := range []uint64{2048, 6144} {
		runWinnerSuite(t, "Shared16-r6 non-4K", lynx.Shared6Config(10, sb), 0, []uint32{1, 10}, -1)
	}
	for _, sb := range []uint64{4608, 5120, 6144, 33280, 65024, 66048} {
		runWinnerSuite(t, "Flat64-r6 non-4K", lynx.Flat6Config(10, sb), 1, []uint32{0, 5}, -1)
	}
}

func TestWinnerFlat64R6(t *testing.T) {
	runWinnerSuite(t, "Flat64-r6 10+6", lynx.Flat6Config(10, 32768), 3, []uint32{0, 1, 2, 5, 6, 7}, 4)
}

func TestWinnerCyc230FlatT16(t *testing.T) {
	runWinnerSuite(t, "Cyc230 Flat-T16 64+16", lynx.Wide16Config(65536), 0, []uint32{0, 17, 45, 70}, -1)
}

func wideRepair(t *testing.T, size int, missing []uint32, policy lynx.ReadPolicy, count int) (*lynx.Schedule, [][]byte, [][]byte, [][]byte) {
	t.Helper()
	p, err := lynx.NewPlan(lynx.Wide16Config(uint64(size)), lynx.ISAAuto)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { p.Close() })
	shards := make([][]byte, p.TotalShards())
	for i := range shards {
		shards[i] = makePattern(i+1, size)
	}
	if err := p.Encode(shards[:64], shards[64:], nil); err != nil {
		t.Fatal(err)
	}
	s, err := p.PrepareRepair(lynx.RepairRequest{Unavailable: missing, Wanted: missing}, policy)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { s.Close() })
	slots := s.Sources()
	if len(slots) != count || len(s.Outputs()) != len(missing) {
		t.Fatalf("got %d sources and %d outputs, want %d and %d", len(slots), len(s.Outputs()), count, len(missing))
	}
	src := make([][]byte, count)
	for i, r := range slots {
		src[i] = shards[r.Node][r.Off : r.Off+r.Len]
	}
	dst := make([][]byte, len(missing))
	for i := range dst {
		dst[i] = make([]byte, size)
	}
	return s, shards, src, dst
}

func TestWide16ManySources(t *testing.T) {
	ws := lynx.NewWorkspace()
	defer ws.Close()
	for _, tc := range []struct {
		name    string
		size    int
		missing []uint32
		policy  lynx.ReadPolicy
		count   int
	}{
		{"exact_e5", 65536, []uint32{0, 2, 4, 6, 8}, lynx.ExactReads(), 295},
		{"exact_e8", 65536, []uint32{0, 2, 4, 6, 8, 10, 12, 14}, lynx.ExactReads(), 352},
		{"device4k_e9", 1 << 20, []uint32{0, 1, 3, 5, 7, 9, 11, 13, 15}, lynx.DeviceReads(4096), 316},
	} {
		t.Run(tc.name, func(t *testing.T) {
			s, shards, src, dst := wideRepair(t, tc.size, tc.missing, tc.policy, tc.count)
			available := slices.Clone(shards)
			for _, node := range tc.missing {
				available[node] = nil
			}
			// Trigger a late validation failure, then reuse the same tables.
			bad := slices.Clone(dst)
			bad[len(bad)-1] = nil
			if err := s.RepairInto(src, bad, ws); err == nil {
				t.Fatal("accepted a short output")
			}
			for _, call := range []func() error{
				func() error { return s.RepairShards(available, dst, ws) },
				func() error { return s.RepairInto(src, dst, ws) },
			} {
				if err := call(); err != nil {
					t.Fatal(err)
				}
				for i, node := range tc.missing {
					if !bytes.Equal(dst[i], shards[node]) {
						t.Fatalf("wrong bytes for node %d", node)
					}
					clear(dst[i])
				}
			}
		})
	}
}

func TestScheduleMetadata(t *testing.T) {
	for _, s := range []*lynx.Schedule{nil, {}} {
		if s.Sources() != nil || s.Outputs() != nil || s.Recipe() != (lynx.Hash{}) ||
			s.LogicalBytes() != 0 || s.PhysicalBytes() != 0 || s.WorkspaceBytes() != 0 {
			t.Fatal("nonzero empty schedule metadata")
		}
	}
	p, err := lynx.NewPlan(lynx.Shared6Config(10, 4096), lynx.ISAAuto)
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()
	s, err := p.PrepareRepair(lynx.RepairRequest{Unavailable: []uint32{0}, Wanted: []uint32{0}}, lynx.ExactReads())
	if err != nil {
		t.Fatal(err)
	}
	info, err := s.IoInfo()
	if err != nil {
		t.Fatal(err)
	}
	size := s.WorkspaceBytes()
	if err := s.Close(); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(s.Sources(), info.Sources) || !slices.Equal(s.Outputs(), info.Outputs) ||
		s.Recipe() != info.RecipeHash || s.LogicalBytes() != info.LogicalBytes ||
		s.PhysicalBytes() != info.PhysicalBytes || s.WorkspaceBytes() != size {
		t.Fatal("Close changed cached schedule metadata")
	}
}

func TestWinnerLRC300MRSumrank(t *testing.T) {
	runWinnerSuite(t, "LRC300 MR-SumRank (12,2,2)", lynx.LrcMRConfig(12, 2, 2, 4096), 0, []uint32{1, 8, 14}, 3)
}

func TestWinnerLRC311And312MRGF8(t *testing.T) {
	cfg311 := lynx.LrcMR2Config(20, 3, 4096)
	cfg311.Layout = lynx.LayoutCircularInterleaved
	runWinnerSuite(t, "LRC311 MR2-GF8 (20,2,3)", cfg311, 0, []uint32{0, 1, 2, 10, 11}, 4)
	runWinnerSuite(t, "LRC312 MR3-GF8 (21,3,3)", lynx.LrcMR3Config(21, 3, 4096), 0, []uint32{0, 1, 7, 8, 14, 15}, 5)
	for i := uint32(0); i < 25; i++ {
		rs, ok := lynx.LrcLogicalToRingSlot(20, 2, 3, i)
		if !ok {
			t.Fatalf("LrcLogicalToRingSlot(%d) failed", i)
		}
		ln, ok := lynx.LrcRingSlotToLogical(20, 2, 3, rs)
		if !ok || ln != i {
			t.Fatalf("LrcRingSlotToLogical(%d) = %d", rs, ln)
		}
	}
	for i := uint32(0); i < 80; i++ {
		ps, ok := lynx.FlatT16LogicalToPhysicalSlot(i, 13)
		if !ok {
			t.Fatalf("FlatT16LogicalToPhysicalSlot(%d) failed", i)
		}
		ln, ok := lynx.FlatT16PhysicalToLogicalSlot(ps, 13)
		if !ok || ln != i {
			t.Fatalf("FlatT16PhysicalToLogicalSlot(%d) = %d", ps, ln)
		}
	}
}

// TestEmbeddedStructCGOCheck2AndRace proves pointer-bearing Go struct buffers
// and concurrent multi-goroutine repair work cleanly under -race and cgocheck2.
func TestEmbeddedStructCGOCheck2AndRace(t *testing.T) {
	type pktNode struct {
		next *pktNode
		buf  [4096]byte
	}
	plan, err := lynx.NewPlan(lynx.LrcMRConfig(12, 2, 2, 4096), lynx.ISAAuto)
	if err != nil {
		t.Fatal(err)
	}
	defer plan.Close()

	anchor := &pktNode{}
	shards := make([][]byte, plan.TotalShards())
	for i := range shards {
		node := &pktNode{next: anchor}
		anchor = node
		if i < plan.DataShards() {
			copy(node.buf[:], makePattern(i+77, 4096))
		}
		shards[i] = node.buf[:]
	}
	if err := plan.Encode(shards[:plan.DataShards()], shards[plan.DataShards():], nil); err != nil {
		t.Fatalf("Encode embedded: %v", err)
	}
	sched, err := plan.PrepareRepair(lynx.RepairRequest{Unavailable: []uint32{0}, Wanted: []uint32{0}}, lynx.ExactReads())
	if err != nil {
		t.Fatal(err)
	}
	defer sched.Close()

	var wg sync.WaitGroup
	errCh := make(chan error, 8)
	for g := 0; g < 4; g++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			ws := lynx.NewWorkspace()
			defer ws.Close()
			outNode := &pktNode{next: anchor}
			for iter := 0; iter < 5; iter++ {
				if err := sched.RepairShards(shards, [][]byte{outNode.buf[:]}, ws); err != nil {
					errCh <- err
					return
				}
				if !bytes.Equal(outNode.buf[:], shards[0]) {
					errCh <- errors.New("concurrent embedded repair mismatch")
					return
				}
			}
		}()
	}
	wg.Wait()
	close(errCh)
	for err := range errCh {
		t.Fatalf("concurrent embedded repair failed: %v", err)
	}
}

func TestP0R2TruncatedAndEmptyHelpersRejected(t *testing.T) {
	cfgs := []lynx.Config{
		lynx.Shared6Config(10, 6144),
		lynx.Flat6Config(10, 6144),
	}
	lossCases := [][]uint32{
		{0},
		{0, 5},
		{0, 1, 2, 5, 10, 13},
	}
	for _, cfg := range cfgs {
		plan, err := lynx.NewPlan(cfg, lynx.ISAAuto)
		if err != nil {
			t.Fatal(err)
		}
		k := plan.DataShards()
		n := plan.TotalShards()
		sb := plan.ShardBytes()
		shards := make([][]byte, n)
		for i := 0; i < n; i++ {
			if i < k {
				shards[i] = makePattern(i+5, sb)
			} else {
				shards[i] = make([]byte, sb)
			}
		}
		ws := lynx.NewWorkspace()
		if err := plan.Encode(shards[:k], shards[k:], ws); err != nil {
			t.Fatal(err)
		}

		for _, erased := range lossCases {
			sched, err := plan.PrepareRepair(lynx.RepairRequest{Unavailable: erased, Wanted: erased}, lynx.ExactReads())
			if err != nil {
				t.Fatal(err)
			}
			info, err := sched.IoInfo()
			if err != nil {
				t.Fatal(err)
			}
			if len(info.Sources) == 0 {
				t.Fatal("expected non-empty sources")
			}
			helperNode := int(info.Sources[0].Node)

			basePartial := make([][]byte, n)
			copy(basePartial, shards)
			for _, e := range erased {
				basePartial[e] = nil
			}

			badVariants := [][]byte{
				nil,
				[]byte{},
				shards[helperNode][:sb-1],
				append(append([]byte(nil), shards[helperNode]...), 0),
			}
			for _, badHelper := range badVariants {
				bad := make([][]byte, n)
				copy(bad, basePartial)
				bad[helperNode] = badHelper

				outputs := make([][]byte, len(erased))
				for i := range outputs {
					outputs[i] = bytes.Repeat([]byte{0xA5}, sb)
				}
				rerr := sched.RepairShards(bad, outputs, ws)
				if rerr == nil {
					t.Fatalf("expected LYNX_INVALID_SIZE for helper len=%d (sb=%d)", len(badHelper), sb)
				}
				var lerr *lynx.Error
				if !errors.As(rerr, &lerr) || lerr.Code != -2 {
					t.Fatalf("expected Code=-2 (LYNX_INVALID_SIZE), got %v", rerr)
				}
				for i, out := range outputs {
					for j, b := range out {
						if b != 0xA5 {
							t.Fatalf("output[%d][%d]=0x%02x mutated on helper validation failure", i, j, b)
						}
					}
				}
			}
			if err := sched.Close(); err != nil {
				t.Fatal(err)
			}
		}
		ws.Close()
		if err := plan.Close(); err != nil {
			t.Fatal(err)
		}
	}
}

func TestP0R2Sector4096RoundedTailPositive(t *testing.T) {
	cfgs := []lynx.Config{
		lynx.Shared6Config(10, 6144),
		lynx.Flat6Config(10, 4608),
		lynx.Flat6Config(10, 6144),
	}
	lossCases := [][]uint32{
		{0},
		{0, 1},
	}
	for _, cfg := range cfgs {
		plan, err := lynx.NewPlan(cfg, lynx.ISAAuto)
		if err != nil {
			t.Fatal(err)
		}
		k := plan.DataShards()
		n := plan.TotalShards()
		sb := plan.ShardBytes()
		shards := make([][]byte, n)
		for i := 0; i < n; i++ {
			if i < k {
				shards[i] = makePattern(i+41, sb)
			} else {
				shards[i] = make([]byte, sb)
			}
		}
		ws := lynx.NewWorkspace()
		if err := plan.Encode(shards[:k], shards[k:], ws); err != nil {
			t.Fatal(err)
		}

		for _, erased := range lossCases {
			sched, err := plan.PrepareRepair(lynx.RepairRequest{Unavailable: erased, Wanted: erased}, lynx.DeviceReads(4096))
			if err != nil {
				t.Fatal(err)
			}
			info, err := sched.IoInfo()
			if err != nil {
				t.Fatal(err)
			}
			crossed := false
			for _, src := range info.Sources {
				if src.Off+src.Len > uint64(sb) {
					crossed = true
					break
				}
			}
			if crossed {
				t.Fatalf("sectorBytes=4096 schedule crossed shardBytes=%d", sb)
			}

			partial := make([][]byte, n)
			copy(partial, shards)
			for _, e := range erased {
				partial[e] = nil
			}
			outputs := make([][]byte, len(erased))
			for i := range outputs {
				outputs[i] = bytes.Repeat([]byte{0xEE}, sb)
			}
			if err := sched.RepairShards(partial, outputs, ws); err != nil {
				t.Fatalf("RepairShards sectorBytes=4096 failed: %v", err)
			}
			for i, e := range erased {
				if !bytes.Equal(outputs[i], shards[e]) {
					t.Fatalf("sector-rounded recovery mismatch on node %d (sb=%d)", e, sb)
				}
			}
			if err := sched.Close(); err != nil {
				t.Fatal(err)
			}
		}
		ws.Close()
		if err := plan.Close(); err != nil {
			t.Fatal(err)
		}
	}
}

func TestInvalidNodesAndSectors(t *testing.T) {
	p, err := lynx.NewPlan(lynx.LrcMRConfig(12, 2, 2, 64), lynx.ISAAuto)
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()
	invalid := func(err error) {
		t.Helper()
		if !errors.Is(err, lynx.ErrInvalidArgument) {
			t.Fatalf("want INVALID_ARGUMENT, got %v", err)
		}
	}
	for _, n := range []uint32{300, 0xffffffff, 256, 255, 16} {
		nodes := []uint32{0, n}
		if n >= lynx.MaxNodes {
			_, err := lynx.MaskFromNodesChecked(nodes...)
			invalid(err)
		}
		_, err = p.PrepareRepair(lynx.RepairRequest{Unavailable: nodes, Wanted: []uint32{0}}, lynx.ExactReads())
		invalid(err)
		_, err = p.Locate(lynx.EcBoundedDistance, nodes, lynx.MaxRadius, nil, nil, nil)
		invalid(err)
		invalid(p.RecoverErasures(nodes, nil, nil))
		_, err = p.CorrectErrors(lynx.EcBoundedDistance, nodes, lynx.MaxRadius, nil, nil, nil)
		invalid(err)
	}
	for _, sector := range []int64{-1, 0, 3, 1 << 32, (1 << 32) + 4096} {
		if int64(int(sector)) != sector {
			continue
		}
		_, err = p.PrepareRepair(lynx.RepairRequest{Unavailable: []uint32{0}, Wanted: []uint32{0}}, lynx.DeviceReads(int(sector)))
		invalid(err)
	}
}

func TestExactReadsAndWorkspaceClose(t *testing.T) {
	cfg := lynx.LrcMRConfig(12, 2, 2, 64)
	if size, err := cfg.RoundShardBytes(63); err != nil || size != 64 {
		t.Fatal(size, err)
	}
	p, err := lynx.NewPlan(cfg, lynx.ISAAuto)
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()
	if plane, err := p.PlaneInfo(0, 0); err != nil || plane.Length != 64 {
		t.Fatal(plane, err)
	}
	sched, err := p.PrepareRepair(lynx.RepairRequest{Unavailable: []uint32{0}, Wanted: []uint32{0}}, lynx.ExactReads())
	if err != nil {
		t.Fatal(err)
	}
	defer sched.Close()
	if sched.PhysicalBytes() != 384 || sched.LogicalBytes() != 384 {
		t.Fatal(sched.PhysicalBytes(), sched.LogicalBytes())
	}
	rebound, err := sched.RebindIO(lynx.DeviceReads(4096))
	if err != nil {
		t.Fatal(err)
	}
	defer rebound.Close()
	if sched.Recipe() != rebound.Recipe() {
		t.Fatal("recipe changed")
	}
	ws := lynx.NewWorkspace()
	shards := make([][]byte, 16)
	for i := range shards {
		shards[i] = makePattern(i+1, 64)
	}
	if err = p.Encode(shards[:12], shards[12:], ws); err != nil {
		t.Fatal(err)
	}
	for _, s := range []*lynx.Schedule{sched, rebound} {
		var src [][]byte
		for _, r := range s.Sources() {
			src = append(src, shards[r.Node][r.Off:r.Off+r.Len])
		}
		out := [][]byte{make([]byte, s.Outputs()[0].Len)}
		if err = s.RepairInto(src, out, ws); err != nil || !bytes.Equal(shards[0], out[0]) {
			t.Fatal("repair", err)
		}
	}
	for _, w := range []*lynx.Workspace{ws, lynx.NewWorkspace()} {
		w.Close()
		if err = p.Verify(shards, nil, w); !errors.Is(err, lynx.ErrClosed) {
			t.Fatal("closed workspace", err)
		}
	}
}

func TestWorkersAndBudget(t *testing.T) {
	cfg := lynx.Shared6Config(10, 262144)
	p, err := lynx.NewPlan(cfg, lynx.ISAAuto)
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()
	info, err := p.Info()
	if err != nil {
		t.Fatal(err)
	}
	mt, err := lynx.NewPlanFromWire(info.Wire, lynx.ISAAuto, lynx.ExecOptions{Workers: 4})
	if err != nil {
		t.Fatal(err)
	}
	defer mt.Close()
	ws := lynx.NewWorkspace()
	defer ws.Close()
	shards := make([][]byte, 16)
	for i := range shards {
		shards[i] = makePattern(i+1, 262144)
	}
	if err = p.Encode(shards[:10], shards[10:], ws); err != nil {
		t.Fatal(err)
	}
	parity := make([][]byte, 6)
	for i := range parity {
		parity[i] = make([]byte, 262144)
	}
	if err = mt.Encode(shards[:10], parity, ws); err != nil {
		t.Fatal(err)
	}
	for i, b := range parity {
		if !bytes.Equal(b, shards[i+10]) {
			t.Fatal("MT parity mismatch")
		}
	}
	original := shards[0]
	shards[0] = make([]byte, len(original))
	if err = mt.RecoverErasures([]uint32{0}, shards, ws); err != nil || !bytes.Equal(shards[0], original) {
		t.Fatal("erasure", err)
	}
	shards[0][0] ^= 1
	if _, err = mt.CorrectErrors(lynx.EcBoundedDistance, nil, 0, shards, nil, ws); err == nil {
		t.Fatal("zero budget accepted corruption")
	}
	if _, err = mt.CorrectErrors(lynx.EcBoundedDistance, nil, lynx.MaxRadius, shards, nil, ws); err != nil || !bytes.Equal(shards[0], original) {
		t.Fatal("correction", err)
	}
}

func TestRebindChangesOnlyPhysicalReads(t *testing.T) {
	p, err := lynx.NewPlan(lynx.Shared6Config(10, 4096), lynx.ISAAuto)
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()
	req := lynx.RepairRequest{Unavailable: []uint32{0}, Wanted: []uint32{0}}
	exact, err := p.PrepareRepair(req, lynx.ExactReads())
	if err != nil {
		t.Fatal(err)
	}
	defer exact.Close()
	device, err := exact.RebindIO(lynx.DeviceReads(4096))
	if err != nil {
		t.Fatal(err)
	}
	defer device.Close()
	if exact.LogicalBytes() != exact.PhysicalBytes() || device.PhysicalBytes() <= exact.PhysicalBytes() ||
		exact.Recipe() != device.Recipe() || device.LogicalBytes() != exact.LogicalBytes() {
		t.Fatal("unexpected device binding")
	}
	for _, r := range device.Sources() {
		if r.Off%4096 != 0 || r.Len%4096 != 0 {
			t.Fatalf("unaligned source: %+v", r)
		}
	}
}

func TestISAWasmSimd128AndLargeLRCPlan(t *testing.T) {
	if lynx.MaxWorkers != 256 {
		t.Fatalf("MaxWorkers = %d, want 256", lynx.MaxWorkers)
	}
	if uint32(lynx.ISAWASMSIMD128) != 8 || lynx.ISAWASMSIMD128.String() != "WASM_SIMD128" {
		t.Fatalf("ISAWASMSIMD128 = %d (%q), want 8 (WASM_SIMD128)", lynx.ISAWASMSIMD128, lynx.ISAWASMSIMD128.String())
	}
	_, err := lynx.NewPlan(lynx.Clay4Config(10, 4096), lynx.ISAWASMSIMD128)
	if err == nil {
		t.Fatal("expected ISAWASMSIMD128 to return PLATFORM_UNSUPPORTED on native host")
	}
	var lerr *lynx.Error
	if !errors.As(err, &lerr) || lerr.Code != -6 {
		t.Fatalf("ISAWASMSIMD128 error = %v, want LYNX_PLATFORM_UNSUPPORTED (-6)", err)
	}

	bigCfg := lynx.LrcMR2Config(20, 3, 16*1024*1024)
	bigCfg.Layout = lynx.LayoutCircularInterleaved
	lp, err := lynx.NewPlan(bigCfg, lynx.ISAAuto)
	if err != nil {
		t.Fatalf("NewPlan 16 MiB LRC311 failed: %v", err)
	}
	defer lp.Close()
	if lp.ShardBytes() != 16*1024*1024 {
		t.Fatalf("ShardBytes = %d, want 16 MiB", lp.ShardBytes())
	}
}

func TestRequireLeavesRepairAuth(t *testing.T) {
	plan, err := lynx.NewPlan(lynx.Clay4Config(10, 4096), lynx.ISAAuto)
	if err != nil {
		t.Fatalf("NewPlan: %v", err)
	}
	defer plan.Close()

	ws := lynx.NewWorkspace()
	defer ws.Close()

	data := make([][]byte, 10)
	for i := range data {
		data[i] = makePattern(300+i, 4096)
	}
	parity := make([][]byte, 4)
	for i := range parity {
		parity[i] = make([]byte, 4096)
	}
	if err := plan.Encode(data, parity, ws); err != nil {
		t.Fatalf("Encode: %v", err)
	}
	shards := append(append([][]byte(nil), data...), parity...)

	sched, err := plan.PrepareRepair(lynx.RepairRequest{
		Unavailable: []uint32{2},
		Wanted:      []uint32{2},
		Trust:       lynx.RequireLeaves,
	}, lynx.ExactReads())
	if err != nil {
		t.Fatalf("PrepareRepair: %v", err)
	}
	defer sched.Close()
	if sched.Trust() != lynx.RequireLeaves {
		t.Fatalf("sched.Trust() = %d, want %d", sched.Trust(), lynx.RequireLeaves)
	}

	out := [][]byte{bytes.Repeat([]byte{0xCC}, 4096)}
	if err := sched.RepairShards(shards, out, ws); err == nil {
		t.Fatal("expected LYNX_AUTH_REQUIRED when auth is nil")
	} else {
		var lerr *lynx.Error
		if !errors.As(err, &lerr) || lerr.Code != -22 {
			t.Fatalf("unauthenticated error = %v, want LYNX_AUTH_REQUIRED (-22)", err)
		}
	}
	for _, b := range out[0] {
		if b != 0xCC {
			t.Fatal("unauthenticated rejection mutated output buffer")
		}
	}

	const stripeID = 42
	const gen = 7
	outRange := sched.Outputs()[0]
	targetDigest, err := plan.LeafDigest(shards[outRange.Node], stripeID, gen, outRange, ws)
	if err != nil {
		t.Fatalf("LeafDigest target: %v", err)
	}
	targetAuth := &lynx.LeafAuth{
		Scheme:     lynx.LeafSha256,
		StripeID:   stripeID,
		Generation: gen,
		Leaves:     []lynx.Leaf{{Generation: gen, Digest: targetDigest}},
	}
	if err := sched.RepairShardsAuth(shards, out, targetAuth, ws); err != nil {
		t.Fatalf("RepairShardsAuth(LeafSha256): %v", err)
	}
	if !bytes.Equal(out[0], shards[2]) {
		t.Fatal("RepairShardsAuth recovered wrong bytes")
	}

	sources := make([][]byte, len(sched.Sources()))
	var flatSrc []byte
	inPieces := make([]lynx.Piece, len(sched.Sources()))
	for i, s := range sched.Sources() {
		ext := shards[s.Node][s.Off : s.Off+s.Len]
		sources[i] = ext
		inPieces[i] = lynx.Piece{Slot: uint32(i), Buffer: 0, SlotOff: 0, BufferOff: uint64(len(flatSrc)), Len: s.Len}
		flatSrc = append(flatSrc, ext...)
	}
	flatDst := bytes.Repeat([]byte{0xEE}, 4096)
	outPieces := []lynx.Piece{{Slot: 0, Buffer: 0, SlotOff: 0, BufferOff: 0, Len: 4096}}
	if err := sched.RepairFlatAuth(flatSrc, inPieces, flatDst, outPieces, targetAuth, ws); err != nil {
		t.Fatalf("RepairFlatAuth(LeafSha256): %v", err)
	}
	if !bytes.Equal(flatDst, shards[2]) {
		t.Fatal("RepairFlatAuth recovered wrong bytes")
	}

	exactRanges := sched.Exact()
	bothLeaves := make([]lynx.Leaf, 0, len(exactRanges)+1)
	for _, ex := range exactRanges {
		d, derr := plan.LeafDigest(shards[ex.Node][ex.Off:ex.Off+ex.Len], stripeID, gen, ex, ws)
		if derr != nil {
			t.Fatalf("LeafDigest helper: %v", derr)
		}
		bothLeaves = append(bothLeaves, lynx.Leaf{Generation: gen, Digest: d})
	}
	bothLeaves = append(bothLeaves, lynx.Leaf{Generation: gen, Digest: targetDigest})
	bothAuth := &lynx.LeafAuth{
		Scheme:     lynx.HelperAndTargetSha256,
		StripeID:   stripeID,
		Generation: gen,
		Leaves:     bothLeaves,
	}
	out[0] = bytes.Repeat([]byte{0x55}, 4096)
	if err := sched.RepairIntoAuth(sources, out, bothAuth, ws); err != nil {
		t.Fatalf("RepairIntoAuth(HelperAndTargetSha256): %v", err)
	}
	if !bytes.Equal(out[0], shards[2]) {
		t.Fatal("RepairIntoAuth recovered wrong bytes")
	}

	forgedLeaves := append([]lynx.Leaf(nil), bothLeaves...)
	forgedLeaves[0].Digest[0] ^= 0x01
	out[0] = bytes.Repeat([]byte{0xAA}, 4096)
	err = sched.RepairIntoAuth(sources, out, &lynx.LeafAuth{
		Scheme:     lynx.HelperAndTargetSha256,
		StripeID:   stripeID,
		Generation: gen,
		Leaves:     forgedLeaves,
	}, ws)
	var lerr *lynx.Error
	if !errors.As(err, &lerr) || lerr.Code != -18 {
		t.Fatalf("forged helper leaf error = %v, want LYNX_INTEGRITY_FAILURE (-18)", err)
	}
	for _, b := range out[0] {
		if b != 0xAA {
			t.Fatal("forged helper rejection mutated caller output")
		}
	}

	err = sched.RepairIntoAuth(sources, out, &lynx.LeafAuth{
		Scheme:     lynx.LeafSha256,
		StripeID:   stripeID,
		Generation: gen - 1,
		Leaves:     []lynx.Leaf{{Generation: gen, Digest: targetDigest}},
	}, ws)
	if !errors.As(err, &lerr) || lerr.Code != -18 {
		t.Fatalf("future leaf generation error = %v, want LYNX_INTEGRITY_FAILURE (-18)", err)
	}
	for _, b := range out[0] {
		if b != 0xAA {
			t.Fatal("future leaf rejection mutated caller output")
		}
	}
}

func TestDiagonalMDSBijectionAndRepair(t *testing.T) {
	for _, L := range []uint64{1, 4, 16} {
		tot := 16 * L
		for _, nd := range []uint32{0, 7, 23, 63, 64, 79} {
			for plane := uint32(0); plane < 16; plane++ {
				for sec := uint64(0); sec < L; sec++ {
					ps, ok := lynx.FlatT16DiagonalLogicalToPhysicalSector(nd, tot, plane, sec)
					if !ok {
						t.Fatalf("LogicalToPhysical failed for nd=%d tot=%d plane=%d sec=%d", nd, tot, plane, sec)
					}
					gotPlane, gotSec, ok2 := lynx.FlatT16DiagonalPhysicalToLogicalSector(nd, tot, ps)
					if !ok2 || gotPlane != plane || gotSec != sec {
						t.Fatalf("PhysicalToLogical mismatch: got (%d,%d,%v) want (%d,%d,true)",
							gotPlane, gotSec, ok2, plane, sec)
					}
				}
			}
		}
	}

	const sb = 65536
	plan, err := lynx.NewPlan(lynx.Wide16DiagonalConfig(sb), lynx.ISAAuto)
	if err != nil {
		t.Fatal(err)
	}
	defer plan.Close()

	shards := make([][]byte, 80)
	for i := 0; i < 64; i++ {
		shards[i] = makePattern(101+i, sb)
	}
	for i := 64; i < 80; i++ {
		shards[i] = make([]byte, sb)
	}
	ws := lynx.NewWorkspace()
	defer ws.Close()

	if err := plan.Encode(shards[:64], shards[64:], ws); err != nil {
		t.Fatalf("Encode diagonal: %v", err)
	}
	if err := plan.Verify(shards, nil, ws); err != nil {
		t.Fatalf("Verify diagonal: %v", err)
	}

	sched, err := plan.PrepareRepair(lynx.RepairRequest{Unavailable: []uint32{21}, Wanted: []uint32{21}}, lynx.DeviceReads(4096))
	if err != nil {
		t.Fatalf("PrepareRepair diagonal: %v", err)
	}
	defer sched.Close()
	if got, want := sched.LogicalBytes(), uint64((139*sb)/16); got != want {
		t.Fatalf("LogicalBytes = %d, want %d", got, want)
	}
	if got := len(sched.Sources()); got != 79 {
		t.Fatalf("len(Sources) = %d, want 79 (1 extent/helper)", got)
	}
	out := [][]byte{make([]byte, sb)}
	if err := sched.RepairShards(shards, out, ws); err != nil {
		t.Fatalf("RepairShards diagonal: %v", err)
	}
	if !bytes.Equal(out[0], shards[21]) {
		t.Fatal("RepairShards diagonal mismatch")
	}
}

func TestR3WorkerPoolOversubscribedAndShortCounts(t *testing.T) {
	// workers = 16 > tile/shard count exercises binding_parallel_for clamping (count <= workers, count == 1).
	cfg := lynx.Shared6Config(6, 4096)
	plan, err := lynx.NewPlan(cfg, lynx.ISAAuto, lynx.ExecOptions{Workers: 16})
	if err != nil {
		t.Fatal(err)
	}
	defer plan.Close()

	shards := make([][]byte, 12)
	for i := 0; i < 6; i++ {
		shards[i] = makePattern(41+i, 4096)
	}
	for i := 6; i < 12; i++ {
		shards[i] = make([]byte, 4096)
	}
	ws := lynx.NewWorkspace()
	defer ws.Close()

	if err := plan.Encode(shards[:6], shards[6:], ws); err != nil {
		t.Fatalf("Encode with oversubscribed workers: %v", err)
	}
	dig, err := plan.StripeDigest(shards[:6], 7, 1, ws)
	if err != nil {
		t.Fatalf("StripeDigest with oversubscribed workers: %v", err)
	}
	auth := &lynx.StripeAuth{StripeID: 7, Generation: 1, ExpectedDigest: dig}
	if err := plan.Verify(shards, auth, ws); err != nil {
		t.Fatalf("Verify with oversubscribed workers: %v", err)
	}
}

func TestR5RecommendWirePackNodeInfoBatchAndAuthPMDS(t *testing.T) {
	reqAuto := lynx.Config{Profile: lynx.ProfileAuto, K: 10, R: 6, ShardBytes: 4096}
	recObj, err := lynx.RecommendProfile(reqAuto, &lynx.Workload{Workload: lynx.WorkloadObject, MinDistance: 7})
	if err != nil {
		t.Fatalf("RecommendProfile object: %v", err)
	}
	if recObj.Profile != lynx.ProfileShared16R6 {
		t.Fatalf("got profile %v, want Shared16R6", recObj.Profile)
	}
	recMut, err := lynx.RecommendProfile(reqAuto, &lynx.Workload{Workload: lynx.WorkloadMutable, MinDistance: 7})
	if err != nil {
		t.Fatalf("RecommendProfile mutable: %v", err)
	}
	if recMut.Profile != lynx.ProfileFlat64R6 {
		t.Fatalf("got profile %v, want Flat64R6", recMut.Profile)
	}

	req512 := lynx.Config{Profile: lynx.ProfileAuto, K: 10, R: 6, ShardBytes: 4608}
	rec512, err := lynx.RecommendProfile(req512, nil)
	if err != nil {
		t.Fatalf("RecommendProfile 4608: %v", err)
	}
	if rec512.Profile != lynx.ProfileFlat64R6 {
		t.Fatalf("got profile %v, want Flat64R6", rec512.Profile)
	}

	reqLRC := lynx.Config{Profile: lynx.ProfileAuto, K: 12, L: 2, R: 3, ShardBytes: 4096}
	recLRC, err := lynx.RecommendProfile(reqLRC, &lynx.Workload{
		Workload:    lynx.WorkloadMutable,
		RequireCaps: lynx.CapAuthPMDS,
	})
	if err != nil {
		t.Fatalf("RecommendProfile LRC: %v", err)
	}
	if recLRC.Profile != lynx.ProfileLRCMR2GF8 {
		t.Fatalf("got profile %v, want LRCMR2GF8", recLRC.Profile)
	}

	info, err := lynx.Describe(recLRC, lynx.ISAAuto)
	if err != nil {
		t.Fatalf("Describe: %v", err)
	}
	hdr, err := lynx.WireUnpack(info.Wire)
	if err != nil {
		t.Fatalf("WireUnpack: %v", err)
	}
	repacked, err := lynx.WirePack(hdr)
	if err != nil {
		t.Fatalf("WirePack: %v", err)
	}
	if repacked != info.Wire {
		t.Fatal("WirePack roundtrip mismatch")
	}
	dw, err := lynx.DescribeWire(repacked, lynx.ISAAuto)
	if err != nil {
		t.Fatalf("DescribeWire: %v", err)
	}
	if dw.WireHash != info.WireHash {
		t.Fatal("DescribeWire WireHash mismatch")
	}

	plan, err := lynx.NewPlanFromWire(repacked, lynx.ISAAuto, lynx.ExecOptions{Workers: 2})
	if err != nil {
		t.Fatalf("NewPlanFromWire: %v", err)
	}
	defer plan.Close()

	n0, err := plan.NodeInfo(0)
	if err != nil || n0.Kind != lynx.NodeData {
		t.Fatalf("NodeInfo(0) = %+v, %v", n0, err)
	}
	n12, err := plan.NodeInfo(12)
	if err != nil || n12.Kind != lynx.NodeLocal {
		t.Fatalf("NodeInfo(12) = %+v, %v", n12, err)
	}
	n14, err := plan.NodeInfo(14)
	if err != nil || n14.Kind != lynx.NodeGlobal {
		t.Fatalf("NodeInfo(14) = %+v, %v", n14, err)
	}

	ws := lynx.NewWorkspace()
	defer ws.Close()
	makeStripe := func(seed int) [][]byte {
		sh := make([][]byte, 17)
		for i := 0; i < 12; i++ {
			sh[i] = makePattern(seed+i, 4096)
		}
		for i := 12; i < 17; i++ {
			sh[i] = make([]byte, 4096)
		}
		if err := plan.Encode(sh[:12], sh[12:], ws); err != nil {
			t.Fatalf("Encode: %v", err)
		}
		return sh
	}
	s1 := makeStripe(100)
	s2 := makeStripe(200)

	for _, obj := range []uint32{lynx.MinBytes, lynx.MinFanout, lynx.MinCost, lynx.MinTime} {
		sched, err := plan.PrepareRepair(lynx.RepairRequest{
			Unavailable: []uint32{0},
			Wanted:      []uint32{0},
			Slow:        []uint32{1},
			Objective:   obj,
			MaxHelpers:  6,
		}, lynx.ExactReads())
		if err != nil {
			t.Fatalf("PrepareRepair obj=%d: %v", obj, err)
		}
		out1 := [][]byte{make([]byte, 4096)}
		out2 := [][]byte{make([]byte, 4096)}
		errs, err := sched.RepairBatch([]lynx.BatchJob{
			{Sources: s1, Outputs: out1, WholeShards: true},
			{Sources: s2, Outputs: out2, WholeShards: true},
		})
		sched.Close()
		if err != nil || len(errs) != 2 || errs[0] != nil || errs[1] != nil {
			t.Fatalf("RepairBatch obj=%d: err=%v errs=%v", obj, err, errs)
		}
		if !bytes.Equal(out1[0], s1[0]) || !bytes.Equal(out2[0], s2[0]) {
			t.Fatalf("RepairBatch output mismatch obj=%d", obj)
		}
	}

	// Authenticated PMDS beyond-half-distance recovery (2 erasures + 1 silent error on d=5 MR-LRC)
	dig, err := plan.StripeDigest(s1[:12], 55, 9, ws)
	if err != nil {
		t.Fatalf("StripeDigest: %v", err)
	}
	auth := &lynx.StripeAuth{StripeID: 55, Generation: 9, ExpectedDigest: dig}
	corrupted := make([][]byte, 17)
	for i := range s1 {
		corrupted[i] = slices.Clone(s1[i])
	}
	clear(corrupted[0])
	clear(corrupted[1])
	corrupted[6][19] ^= 0x3C
	rep, err := plan.CorrectErrors(lynx.EcAuthPMDS, []uint32{0, 1}, 1, corrupted, auth, ws)
	if err != nil {
		t.Fatalf("CorrectErrors(EcAuthPMDS): %v", err)
	}
	if !rep.Authenticated || rep.Errors != 1 || !rep.ErrorNodes.Contains(6) {
		t.Fatalf("unexpected ErrorReport: %+v", rep)
	}
	for i := range s1 {
		if !bytes.Equal(corrupted[i], s1[i]) {
			t.Fatalf("shard %d mismatch after EcAuthPMDS", i)
		}
	}

	// Multi-worker RepairFlat & RepairFlatAuth with cgocheck2 pinning + concurrent GC stress
	mtPlan, err := lynx.NewPlanFromWire(repacked, lynx.ISAAuto, lynx.ExecOptions{Workers: 4})
	if err != nil {
		t.Fatalf("NewPlanFromWire(Workers: 4): %v", err)
	}
	defer mtPlan.Close()
	fSched, err := mtPlan.PrepareRepair(lynx.RepairRequest{
		Unavailable: []uint32{0},
		Wanted:      []uint32{0},
	}, lynx.ExactReads())
	if err != nil {
		t.Fatalf("PrepareRepair flat: %v", err)
	}
	defer fSched.Close()
	srcs := fSched.Sources()
	outs := fSched.Outputs()
	var flatSrc []byte
	inPcs := make([]lynx.Piece, len(srcs))
	for i, sr := range srcs {
		off := uint64(len(flatSrc))
		flatSrc = append(flatSrc, s1[sr.Node][sr.Off:sr.Off+sr.Len]...)
		inPcs[i] = lynx.Piece{Slot: uint32(i), Buffer: 0, SlotOff: 0, BufferOff: off, Len: sr.Len}
	}
	outPcs := []lynx.Piece{{Slot: 0, Buffer: 0, SlotOff: 0, BufferOff: 0, Len: outs[0].Len}}
	leafDig, err := mtPlan.LeafDigest(s1[0], 55, 9, outs[0], ws)
	if err != nil {
		t.Fatalf("LeafDigest: %v", err)
	}
	leafAuth := &lynx.LeafAuth{
		Scheme:     lynx.LeafSha256,
		StripeID:   55,
		Generation: 9,
		Leaves:     []lynx.Leaf{{Generation: 9, Digest: leafDig}},
	}
	var wg sync.WaitGroup
	for g := 0; g < 4; g++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			lws := lynx.NewWorkspace()
			defer lws.Close()
			srcCopy := slices.Clone(flatSrc)
			inCopy := slices.Clone(inPcs)
			outCopy := slices.Clone(outPcs)
			dstBuf := make([]byte, outs[0].Len)
			for iter := 0; iter < 12; iter++ {
				clear(dstBuf)
				if err := fSched.RepairFlatAuth(srcCopy, inCopy, dstBuf, outCopy, leafAuth, lws); err != nil {
					t.Errorf("RepairFlatAuth: %v", err)
					return
				}
				if !bytes.Equal(dstBuf, s1[0]) {
					t.Errorf("RepairFlatAuth output mismatch")
					return
				}
			}
		}()
	}
	wg.Wait()
}
