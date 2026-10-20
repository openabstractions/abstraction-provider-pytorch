package torch

import (
	"context"
	"sync"
	"testing"

	inference "github.com/openabstractions/abstraction-inference/go"
	wire "github.com/openabstractions/abstraction-inference/go/abstraction/inference/api"
)

// A picture whose set the engine loads for it records that load in its
// request's timing, and the next picture, served by the loaded set, records
// none.
func TestAPictureRecordsTheLoadItWaitedFor(t *testing.T) {
	engineRuns(t)
	f := newTorchFixture(t)
	h := f.imageHost(t, newFakeLeases(), nil)
	cfg := ProviderConfig(h, nil)
	var mu sync.Mutex
	var records []inference.Record
	cfg.Record = func(r inference.Record) {
		mu.Lock()
		records = append(records, r)
		mu.Unlock()
	}
	cfg.PrepareContentWrite = func(context.Context, inference.Subject, string, string, int64) (inference.ContentCommitter, inference.ContentOutcome) {
		return func(context.Context, string, []byte) inference.ContentOutcome { return inference.ContentResolved }, inference.ContentResolved
	}
	provider, err := inference.New(cfg)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = provider.Close() })
	caller := inference.Subject{Account: "S-1-5-21-fixture", Program: `C:\apps\opencode.exe`}
	picture := func() {
		t.Helper()
		req := imageRequest("a lighthouse at dusk")
		req.Guarantees = []wire.RequestGuarantee{wire.RequestGuaranteeLocalOnly}
		a := provider.StartImage(t.Context(), caller, req)
		if a.Outcome != wire.StartOutcomeAccepted {
			t.Fatalf("admission %+v", a)
		}
		for cursor := int64(0); ; {
			page := provider.ObserveImage(t.Context(), caller, a.Operation, cursor, 256, 65536, 1000)
			if page.Outcome != wire.PageOutcomePage {
				t.Fatalf("observe %+v", page)
			}
			for _, delta := range page.Deltas {
				cursor = delta.Sequence + 1
				if delta.ImageEnd != nil {
					if delta.ImageEnd.Outcome != wire.ReplyOutcomeCompleted {
						t.Fatalf("end %+v; log %s", delta.ImageEnd, f.log())
					}
					return
				}
			}
		}
	}
	picture()
	picture()
	// Close waits for each run, which records its request after its end.
	if err := provider.Close(); err != nil {
		t.Fatal(err)
	}
	mu.Lock()
	defer mu.Unlock()
	if len(records) != 2 {
		t.Fatalf("%d records, want 2", len(records))
	}
	if timing := records[0].Timing; timing == nil || timing.LoadMS == nil || timing.Load != "cold" {
		t.Fatalf("the first picture's timing %+v, want its load", timing)
	}
	if timing := records[1].Timing; timing != nil && timing.LoadMS != nil {
		t.Fatalf("the second picture recorded a load of %d ms", *timing.LoadMS)
	}
}
