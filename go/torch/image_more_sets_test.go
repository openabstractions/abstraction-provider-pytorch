package torch

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	identity "github.com/openabstractions/abstraction-identity"
	"github.com/openabstractions/abstraction-identity/listen"
	res "github.com/openabstractions/abstraction-resource/go/abstraction/resource"
	"github.com/openabstractions/abstraction-resource/go/holder"
	"github.com/openabstractions/abstraction-resource/go/instrument"
	"github.com/openabstractions/abstraction-resource/go/service"
)

// standInSet is a loaded set's component that only records its stop.
type standInSet struct {
	mu      sync.Mutex
	stopped bool
}

func (s *standInSet) PID() int                    { return 0 }
func (s *standInSet) Ready(context.Context) error { return nil }
func (s *standInSet) Alive() bool                 { s.mu.Lock(); defer s.mu.Unlock(); return !s.stopped }
func (s *standInSet) Stop() bool                  { s.mu.Lock(); defer s.mu.Unlock(); s.stopped = true; return true }

var moreSetsEndpoints atomic.Uint64

// moreSetsLeases is the real resource service with a stand-in memory of
// capacity bytes, served on a test endpoint, and its lease and table clients.
func moreSetsLeases(t *testing.T, capacity int64) (*res.LeasesClient, *res.TableClient) {
	t.Helper()
	in := instrument.NewFixed()
	in.Set(instrument.Memory, instrument.FixedResource{Capacity: capacity})
	table := service.NewTable(in, nil, time.Nanosecond)
	permit := func(context.Context, *identity.Peer, string, string) error { return nil }
	standing := func(context.Context, service.Subject, string, string) error { return nil }
	book, err := service.OpenBook(service.BookOptions{Table: table, Hold: permit, Standing: standing, Settle: time.Second})
	if err != nil {
		t.Fatal(err)
	}
	endpoint := listen.Endpoint(fmt.Sprintf("torch-more-sets-%d-%d", os.Getpid(), moreSetsEndpoints.Add(1)))
	if err := listen.CanEver(endpoint, service.Bound); err != nil {
		t.Skip("this platform cannot bind callers here: ", err)
	}
	host, err := service.Listen(endpoint, table)
	if err != nil {
		t.Fatal(err)
	}
	if err := host.EnablePolicy(permit); err != nil {
		t.Fatal(err)
	}
	if err := host.EnableLeases(book); err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan error, 1)
	go func() { done <- host.Serve(ctx) }()
	t.Cleanup(func() { cancel(); host.Close(); <-done })
	return res.NewLeasesClient(listen.FrameClient{Endpoint: endpoint}), res.NewTableClient(listen.FrameClient{Endpoint: endpoint})
}

// An image-only engine with More sets keeps no count of its own: through
// the real holder and lease service, three held sets load side by side
// while memory allows. With too little memory for a fourth, the idle set
// loaded longest ago gives way, and a set answering a request keeps
// serving. A set whose files are not held is refused before anything gives
// way.
func TestMoreSetsLoadWhileMemoryAllowsAndIdleSetGivesWay(t *testing.T) {
	ctx := context.Background()
	const gib = int64(1) << 30
	state := t.TempDir()
	place := func(set TorchModelSet) TorchSetPlace {
		return TorchSetPlace{Set: set, Places: TorchModelPlaces(state, set), ModelRecord: TorchModelRecord(state, set)}
	}
	compact, full, zimage := Flux2Klein4BCompactTorch, Flux2Klein4BTorch, ZImageTurboTorch
	fourth := ZImageTurboTorch
	fourth.Name = "z-image-turbo-second"
	// The stand-in memory holds three sets of one GiB each.
	compact.Lease, full.Lease, zimage.Lease, fourth.Lease = gib, gib, gib, gib
	engine := &TorchEngine{Python: filepath.Join(state, "venv", "Scripts", "python.exe"), Set: compact,
		Places: TorchModelPlaces(state, compact), ModelRecord: TorchModelRecord(state, compact), State: filepath.Join(state, "torch"),
		More: []TorchSetPlace{place(full), place(zimage), place(fourth)}}
	leases, table := moreSetsLeases(t, 3*gib)
	h, err := New(Options{Leases: leases, Table: table, Resource: instrument.Memory, Idle: time.Hour,
		Image: &ImageOptions{Torch: engine}, OnError: func(err error) { t.Log(err) }})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(h.Close)
	running, stop := context.WithCancel(ctx)
	t.Cleanup(stop)
	go h.Run(running)
	all := []TorchModelSet{compact, full, zimage, fourth}
	held := map[string]bool{}
	for _, set := range all {
		held[set.Name] = true
	}
	h.torch.presentCheck = func(_ context.Context, sp TorchSetPlace) error {
		if !held[sp.Set.Name] {
			return refuse(NoEngine, "the %s files are not held", sp.Set.Name)
		}
		return nil
	}
	answering := map[string]*atomic.Bool{}
	for _, set := range all {
		answering[set.Name] = &atomic.Bool{}
		h.torch.active[set.Name] = answering[set.Name].Load
	}
	loaded := map[string]*standInSet{}
	var loadedMu sync.Mutex
	h.torch.standIn = func(_ context.Context, sp TorchSetPlace) (holder.Owned, error) {
		loadedMu.Lock()
		defer loadedMu.Unlock()
		loaded[sp.Set.Name] = &standInSet{}
		return loaded[sp.Set.Name], nil
	}
	load := func(name string) error {
		_, err := h.torch.ensure(ctx, name)
		return err
	}
	resident := func() []string {
		var out []string
		for _, set := range all {
			if h.Loaded(set.Name) {
				out = append(out, set.Name)
			}
		}
		return out
	}
	for _, set := range []TorchModelSet{compact, full, zimage} {
		if err := load(set.Name); err != nil {
			t.Fatalf("load %s: %v", set.Name, err)
		}
	}
	if got := resident(); !slices.Equal(got, []string{compact.Name, full.Name, zimage.Name}) {
		t.Fatalf("three sets that fit are not resident side by side: %v", got)
	}
	// A set whose files are not held is refused before any loaded set gives
	// way or a lease is asked for it.
	held[fourth.Name] = false
	if err := load(fourth.Name); err == nil {
		t.Fatal("a set that is not held loaded")
	}
	if got := resident(); len(got) != 3 || h.Loaded(fourth.Name) {
		t.Fatalf("a refused set changed the resident sets: %v", got)
	}
	held[fourth.Name] = true
	// full answers a request; compact, loaded longest ago, is idle and gives
	// way to the fourth set.
	answering[full.Name].Store(true)
	if err := load(fourth.Name); err != nil {
		t.Fatalf("load %s: %v", fourth.Name, err)
	}
	loadedMu.Lock()
	compactStopped, fullStopped := loaded[compact.Name].stopped, loaded[full.Name].stopped
	loadedMu.Unlock()
	if got := resident(); !slices.Equal(got, []string{full.Name, zimage.Name, fourth.Name}) || !compactStopped || fullStopped {
		t.Fatalf("resident %v, compact stopped %v, full stopped %v", got, compactStopped, fullStopped)
	}
}
