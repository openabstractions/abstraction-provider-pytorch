//go:build windows

package torch

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"log"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	wire "github.com/openabstractions/abstraction-inference/go/abstraction/inference/api"
	"github.com/openabstractions/abstraction-provider-kit/go/modelfiles"
	"github.com/openabstractions/abstraction-provider-kit/go/modelpack"
)

// mains reads mains power and idle cores.
type mains struct{}

func (mains) OnBattery() (bool, error) { return false, nil }
func (mains) CoresBusy(context.Context, time.Duration, time.Duration) (float64, error) {
	return 0, nil
}

type packageLog struct {
	mu sync.Mutex
	b  strings.Builder
}

func (l *packageLog) logf(format string, args ...any) {
	l.mu.Lock()
	defer l.mu.Unlock()
	fmt.Fprintf(&l.b, format+"\n", args...)
}

func (l *packageLog) String() string {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.b.String()
}

// packageFixture writes the runtime's model store with an admitted package
// of the set's first model file, recorded in its catalogue, and removes the
// plain file where it was placed: the engine can load it only from the
// package. vouched admits the package by its bytes digest alone, so OA
// holds no span record of the file; otherwise the admission decodes it and
// writes the record.
func packageFixture(t *testing.T, vouched bool) (*torchFixture, *modelpack.Loader, *modelpack.Catalogue, *modelfiles.SpanRecords, VideoModelFile, string, *packageLog) {
	t.Helper()
	f := newTorchFixture(t)
	if f.engine.Sandbox == "" {
		t.Skip("no sandbox component: packages reach only a contained engine")
	}
	file := f.engine.Set.Files[0]
	placed := loosePlaces(f.engine.Places)[file.Name]
	data, err := os.ReadFile(placed)
	if err != nil {
		t.Fatal(err)
	}
	store := filepath.Join(t.TempDir(), "models")
	folders := modelpack.Folders(store)
	recs, err := modelfiles.OpenSpanRecords(folders.Spans)
	if err != nil {
		t.Fatal(err)
	}
	adm, err := modelpack.OpenAdmissions(folders.Admissions)
	if err != nil {
		t.Fatal(err)
	}
	logs := &packageLog{}
	catalogue, err := modelpack.OpenCatalogue(modelpack.CatalogueOptions{Context: t.Context(), Dir: folders.Catalogue, Logf: logs.logf})
	if err != nil {
		t.Fatal(err)
	}
	var buf bytes.Buffer
	if _, err := modelpack.WriteZip(&buf, []modelpack.ArchiveSource{{Path: file.Name, Data: data}},
		modelpack.Rates{BF16: 15e9, F16: 15e9, Disk: 6.5e9}, nil); err != nil {
		t.Fatal(err)
	}
	sum := sha256.Sum256(buf.Bytes())
	archive := "sha256:" + hex.EncodeToString(sum[:])
	if err := os.MkdirAll(folders.Packages, 0o700); err != nil {
		t.Fatal(err)
	}
	pack := filepath.Join(folders.Packages, hex.EncodeToString(sum[:])+".oa.zip")
	if err := os.WriteFile(pack, buf.Bytes(), 0o600); err != nil {
		t.Fatal(err)
	}
	object := "sha256:" + file.SHA256
	o := modelpack.AdmitOptions{Object: object}
	if vouched {
		o.Archive = archive
	}
	if _, err := modelpack.Admit(context.Background(), adm, recs, pack, o); err != nil {
		t.Fatal(err)
	}
	if err := catalogue.RecordAdmitted(adm, recs, archive, object); err != nil {
		t.Fatal(err)
	}
	loader, err := modelpack.OpenLoader(store, modelpack.LoaderOptions{Context: t.Context(), Name: "pytorch", Conditions: mains{}, Logf: logs.logf})
	if err != nil {
		t.Fatal(err)
	}
	ownSpans, err := modelfiles.OpenSpanRecords(filepath.Join(t.TempDir(), "spans"))
	if err != nil {
		t.Fatal(err)
	}
	f.engine.Memory = &ModelMemory{Records: ownSpans}
	f.engine.Packages = loader
	if err := os.Remove(placed); err != nil {
		t.Fatal(err)
	}
	return f, loader, catalogue, recs, file, archive, logs
}

// Provider kit INF-MP17, rulings 2026-11-22 §2: a model file whose plain
// copy is gone loads from its admitted package in OA's model store. A
// package is filled into a section with no hash on the way and lent at
// once; its proof after the loan reports the proven fill to the catalogue.
// For a vouched package, which OA had not hashed, that proof hashes the
// whole file and writes OA's span record.
func TestTorchLoadsFromAnAdmittedPackage(t *testing.T) {
	engineRuns(t)
	for _, c := range []struct {
		name    string
		vouched bool
	}{{"decoded admission", false}, {"vouched admission", true}} {
		t.Run(c.name, func(t *testing.T) {
			f, loader, catalogue, recs, file, archive, logs := packageFixture(t, c.vouched)
			h := f.host(t, newFakeLeases(), nil)
			op := startVideo(t, h, f.request(t, "job-package"))
			observed := awaitVideo(t, h, op, wire.VideoStateCompleted, wire.VideoStateFailed)
			if observed.Status != wire.VideoStateCompleted {
				t.Fatalf("observed %+v; log %s; loader:\n%s", observed, f.log(), logs)
			}
			loader.Wait()
			entry := f.records(t)[0]["load"].(map[string]any)["files"].(map[string]any)[file.Role].(map[string]any)
			if entry["lend"] != "memory" || entry["path"] != nil {
				t.Fatalf("%s reached the engine as %v", file.Role, entry)
			}
			e, ok := catalogue.Lookup("sha256:" + file.SHA256)
			i := slices.IndexFunc(e.Representations, func(r modelpack.Representation) bool { return r.Digest == archive })
			if !ok || i < 0 {
				t.Fatalf("entry %+v", e)
			}
			if !e.Representations[i].FillProven {
				t.Fatalf("the proven fill was not reported; loader:\n%s", logs)
			}
			if _, ok := recs.Lookup("sha256:" + file.SHA256); !ok {
				t.Fatal("the first proof wrote no span record")
			}
		})
	}
}

// Provider kit INF-MP16, INF-MP17: without sections the engine reads each
// held file through a handle, and each file the load proves where it lies
// is recorded in OA's catalogue as read by path, so its plain file stays.
func TestTorchWithoutSectionsRecordsItsHandleReads(t *testing.T) {
	engineRuns(t)
	f := newTorchFixture(t)
	store := filepath.Join(t.TempDir(), "models")
	logs := &packageLog{}
	catalogue, err := modelpack.OpenCatalogue(modelpack.CatalogueOptions{Context: t.Context(), Dir: modelpack.Folders(store).Catalogue, Logf: logs.logf})
	if err != nil {
		t.Fatal(err)
	}
	loader, err := modelpack.OpenLoader(store, modelpack.LoaderOptions{Context: t.Context(), Name: "pytorch", Conditions: mains{}, Logf: logs.logf})
	if err != nil {
		t.Fatal(err)
	}
	f.engine.Memory, f.engine.Packages = nil, loader
	h := f.host(t, newFakeLeases(), nil)
	op := startVideo(t, h, f.request(t, "job-handles"))
	if observed := awaitVideo(t, h, op, wire.VideoStateCompleted, wire.VideoStateFailed); observed.Status != wire.VideoStateCompleted {
		t.Fatalf("observed %+v; log %s", observed, f.log())
	}
	for _, file := range f.engine.Set.Files {
		e, ok := catalogue.Lookup("sha256:" + file.SHA256)
		if !ok || !e.PathReaders || len(e.Representations) != 1 || e.Representations[0].Kind != modelpack.KindPlain {
			t.Fatalf("%s: entry %+v (%v); loader:\n%s", file.Role, e, ok, logs)
		}
	}
}

// Provider kit INF-MP16 ("A plain file that left"): a load that cannot
// fill a section from the package after the plain file left still loads.
// Without sections the plain file is decoded again where it was placed and
// read through its handle; with a section the memory count refused, the
// plain file is decoded again and lent as its file. Either way the file
// holds the object's bytes and the catalogue keeps it, read by path.
func TestTorchRestoresAPlainFileThatLeft(t *testing.T) {
	engineRuns(t)
	for _, c := range []struct {
		name  string
		setup func(*torchFixture)
	}{
		{"no sections", func(f *torchFixture) { f.engine.Memory = nil }},
		{"section refused", func(f *torchFixture) {
			f.engine.Memory.Hold = func(int64) (func(), error) { return nil, errors.New("the memory count refused the section") }
		}},
	} {
		t.Run(c.name, func(t *testing.T) {
			f, loader, catalogue, _, file, _, logs := packageFixture(t, false)
			placed := loosePlaces(f.engine.Places)[file.Name]
			c.setup(f)
			h := f.host(t, newFakeLeases(), nil)
			op := startVideo(t, h, f.request(t, "job-restore"))
			if observed := awaitVideo(t, h, op, wire.VideoStateCompleted, wire.VideoStateFailed); observed.Status != wire.VideoStateCompleted {
				t.Fatalf("observed %+v; log %s; loader:\n%s", observed, f.log(), logs)
			}
			loader.Wait()
			raw, err := os.ReadFile(placed)
			if err != nil {
				t.Fatalf("the plain file was not restored: %v; loader:\n%s", err, logs)
			}
			if sum := sha256.Sum256(raw); hex.EncodeToString(sum[:]) != file.SHA256 {
				t.Fatal("the restored file is not the object")
			}
			e, ok := catalogue.Lookup("sha256:" + file.SHA256)
			if !ok || !e.PathReaders || !e.Has(modelpack.KindPlain) {
				t.Fatalf("entry %+v (%v)", e, ok)
			}
		})
	}
}

// Provider kit INF-MP16: a package a proof found damaged is never decoded
// into a plain file. With no download archive the load fails, and one line
// tells the person to download the model again.
func TestTorchDamagedPackageWithNoPlainFileTellsThePerson(t *testing.T) {
	engineRuns(t)
	f, _, catalogue, _, file, archive, _ := packageFixture(t, false)
	if err := catalogue.MarkDamaged(archive, "sha256:"+file.SHA256); err != nil {
		t.Fatal(err)
	}
	var logged bytes.Buffer
	log.SetOutput(&logged)
	t.Cleanup(func() { log.SetOutput(os.Stderr) })
	h := f.host(t, newFakeLeases(), nil)
	op := startVideo(t, h, f.request(t, "job-damaged"))
	if observed := awaitVideo(t, h, op, wire.VideoStateCompleted, wire.VideoStateFailed); observed.Status != wire.VideoStateFailed {
		t.Fatalf("observed %+v", observed)
	}
	if !strings.Contains(logged.String(), "download the model again") {
		t.Fatalf("log:\n%s", logged.String())
	}
	if _, err := os.Lstat(loosePlaces(f.engine.Places)[file.Name]); !os.IsNotExist(err) {
		t.Fatalf("a plain file was written from a damaged package: %v", err)
	}
}
