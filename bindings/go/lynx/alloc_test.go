//go:build go1.24 && !race

package lynx_test

import (
	"testing"

	"github.com/catid/lynx/bindings/go/lynx"
)

// cgo noescape is available from Go 1.24. Race instrumentation changes allocation counts.
func TestWarmWide16Allocations(t *testing.T) {
	s, shards, src, dst := wideRepair(t, 65536, []uint32{0, 2, 4, 6, 8, 10, 12, 14}, lynx.ExactReads(), 352)
	ws := lynx.NewWorkspace()
	defer ws.Close()
	run := func() {
		if err := s.RepairShards(shards, dst, ws); err != nil {
			t.Fatal(err)
		}
		if err := s.RepairInto(src, dst, ws); err != nil {
			t.Fatal(err)
		}
	}
	if count := testing.AllocsPerRun(100, run); count != 0 {
		t.Fatalf("warm 352-source repairs allocated %.1f times", count)
	}
}

func TestWarmAllocations(t *testing.T) {
	p, err := lynx.NewPlan(lynx.Shared6Config(10, 4096), lynx.ISAAuto)
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()
	sched, err := p.PrepareRepair(lynx.RepairRequest{Unavailable: []uint32{0}, Wanted: []uint32{0}}, lynx.ExactReads())
	if err != nil {
		t.Fatal(err)
	}
	defer sched.Close()
	ws := lynx.NewWorkspace()
	defer ws.Close()
	shards := make([][]byte, p.TotalShards())
	for i := range shards {
		shards[i] = makePattern(i+1, 4096)
	}
	var src [][]byte
	for _, r := range sched.Sources() {
		src = append(src, shards[r.Node][r.Off:r.Off+r.Len])
	}
	dst := [][]byte{make([]byte, 4096)}
	run := func() {
		if err := p.Encode(shards[:10], shards[10:], ws); err != nil {
			t.Fatal(err)
		}
		if err := p.Verify(shards, nil, ws); err != nil {
			t.Fatal(err)
		}
		if err := sched.RepairInto(src, dst, ws); err != nil {
			t.Fatal(err)
		}
	}
	if count := testing.AllocsPerRun(100, run); count != 0 {
		t.Fatalf("warm encode + verify + repair allocated %.1f times", count)
	}
}
