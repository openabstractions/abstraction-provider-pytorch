package torch

import (
	"bufio"
	"bytes"
	"context"
	"errors"
	"io/fs"
	"log"
	"os"
	"path/filepath"
	"strings"

	"github.com/openabstractions/abstraction-facade/go/programfiles"
	identity "github.com/openabstractions/abstraction-identity"
	"github.com/openabstractions/abstraction-identity/go/trustedpath"
	"github.com/openabstractions/abstraction-provider-kit/go/modelfiles"
	storage "github.com/openabstractions/abstraction-storage/go"
)

// heldModels is a set's model files as the engine reaches them: each local
// file held where it was placed and proved (KIT-M1), and each file missing
// or refused here as the archive's reference, filled into a section and
// proved before it is lent (PYTORCH-T12, storage STO-D2).
type heldModels struct {
	holds []*programfiles.Hold
	// finals is each file's held final path by its index in the set's
	// Files, "" for a file the archive serves.
	finals []string
	// refs is each file's archive reference by the same index; zero for a
	// local file.
	refs []storage.Ref
	// packaged marks each file by the same index that OA's model store
	// serves from an admitted package, its plain file missing or refused
	// (provider kit INF-MP17).
	packaged []bool
	// placed is each packaged file's path in the places record by the same
	// index, where a load whose section is refused decodes its plain file
	// again (provider kit INF-MP16, "A plain file that left"); "" when the
	// record names none.
	placed []string
}

// Paths is each file's held final path, "" for a file the archive serves.
func (h *heldModels) Paths() []string { return h.finals }

// Release lets go of every local file held.
func (h *heldModels) Release() error {
	var failures []error
	for _, hold := range h.holds {
		if err := hold.Release(); err != nil {
			failures = append(failures, err)
		}
	}
	return errors.Join(failures...)
}

// archived reports whether file i is served by the archive.
func (h *heldModels) archived(i int) bool { return i < len(h.refs) && h.refs[i].Digest != "" }

// fromPackage reports whether file i is served by its package.
func (h *heldModels) fromPackage(i int) bool { return i < len(h.packaged) && h.packaged[i] }

// placedAt is where the places record names file i when its package
// serves it, else "".
func (h *heldModels) placedAt(i int) string {
	if i < len(h.placed) {
		return h.placed[i]
	}
	return ""
}

// archiveServes reports whether a set's file may come from the archive:
// the provider has one and lends sections to a sandboxed engine, the only
// way an archived file reaches the engine (never a path, never in place).
func (e TorchEngine) archiveServes() bool {
	return e.Archive != nil && e.Memory.sections() && e.Sandbox != ""
}

// packagesServe reports whether a set's file may come from its admitted
// package in OA's model store: the provider loads through the store and
// lends to a sandboxed engine, the only way a package reaches it.
func (e TorchEngine) packagesServe() bool {
	return e.Memory.sections() && e.Packages != nil && e.Sandbox != ""
}

// elsewhereServes reports whether a file missing where it was placed may
// still load: from the archive or from its package.
func (e TorchEngine) elsewhereServes() bool { return e.archiveServes() || e.packagesServe() }

// holdModels proves and holds sp's model files where they were placed. When
// that fails and the archive serves, each file is taken from where it was
// placed when it is there and proves, and otherwise from the archive when
// the archive finds its digest: local first, then the archive. A file found
// in neither place refuses with the placed files' own error. A file whose
// admitted package OA's model store holds is served from the package
// before the archive is asked. tell writes
// one log line per file the archive serves, naming the source and no path:
// the load does, the check before its lease does not.
func (e TorchEngine) holdModels(ctx context.Context, sp TorchSetPlace, tell bool) (*heldModels, error) {
	models, err := modelPlaced(sp)
	if err == nil {
		hold, holdErr := e.Files.LaunchPlaced(ctx, sp.Set.Name, models, sp.ModelRecord)
		if holdErr == nil {
			e.markWhenDisproved(ctx, sp, hold)
			e.recordHandleReads(sp, hold.Paths())
			return &heldModels{holds: []*programfiles.Hold{hold}, finals: hold.Paths(), refs: make([]storage.Ref, len(models))}, nil
		}
		err = holdErr
	}
	if !e.elsewhereServes() {
		// An engine with no sections reads the plain files: one OA's
		// catalogue removed is decoded again from its package where it was
		// placed, and the set is held once more.
		if e.restoreLeft(ctx, sp) {
			return e.holdModels(ctx, sp, tell)
		}
		e.tellLeft(sp)
		return nil, err
	}
	where := loosePlaces(sp.Places)
	h := &heldModels{finals: make([]string, len(sp.Set.Files)), refs: make([]storage.Ref, len(sp.Set.Files)),
		packaged: make([]bool, len(sp.Set.Files)), placed: make([]string, len(sp.Set.Files))}
	for i, f := range sp.Set.Files {
		if p := where[f.Name]; p != "" {
			placed := []programfiles.Placed{{Path: p, Size: f.Size, SHA256: f.SHA256, Owners: modelOwners(sp, f), Alongside: true}}
			hold, holdErr := e.Files.LaunchPlaced(ctx, sp.Set.Name+" "+f.Role, placed, sp.ModelRecord+"."+f.Role)
			if holdErr == nil {
				e.markWhenDisproved(ctx, sp, hold)
				h.holds = append(h.holds, hold)
				h.finals[i] = hold.Paths()[0]
				continue
			}
		}
		if e.packagesServe() {
			if _, ok := e.Packages.Package("sha256:" + f.SHA256); ok {
				h.packaged[i], h.placed[i] = true, where[f.Name]
				if tell {
					log.Printf("pytorch: %s %s is filled from its package", sp.Set.Name, f.Role)
				}
				continue
			}
		}
		if !e.archiveServes() {
			e.tellLeft(sp)
			//unchecked: the refusal is the error returned; a failed close leaves only read-shared handles
			h.Release()
			return nil, err
		}
		// The section is counted at the pinned size and filled at the
		// archive file's size: a file of another size never fills it.
		ref, ok := e.Archive.Find("sha256:" + f.SHA256)
		if ok && ref.Size != f.Size {
			log.Printf("pytorch: %s %s: the archive copy is %d bytes, the pin %d; it is not used", sp.Set.Name, f.Role, ref.Size, f.Size)
			ok = false
		}
		if !ok {
			e.tellLeft(sp)
			//unchecked: the refusal is the error returned; a failed close leaves only read-shared handles
			h.Release()
			return nil, err
		}
		h.refs[i] = ref
		if !tell {
			continue
		}
		log.Printf("pytorch: %s %s is filled from the archive", sp.Set.Name, f.Role)
	}
	return h, nil
}

// markWhenDisproved marks sp not installed when the proof alongside hold's
// load finds a file other than the pinned one, as a refused load does, so
// the set's next request is refused before any lease until models install
// or check proves it again. A proof that stops without a verdict marks
// nothing. The proof outlives the load's call and carries no caller.
func (e TorchEngine) markWhenDisproved(ctx context.Context, sp TorchSetPlace, hold *programfiles.Hold) {
	if !hold.Proving() {
		return
	}
	go func() {
		err := hold.Proved(identity.WithoutCallPeer(context.WithoutCancel(ctx)))
		var mismatch *programfiles.MismatchError
		if errors.As(err, &mismatch) {
			markUnproven(sp.Places, err, e.report)
		}
	}()
}

// modelOwners are the owners the places record names for f, or none.
func modelOwners(sp TorchSetPlace, f VideoModelFile) trustedpath.Owners {
	if _, owners, err := readFilePlaces(sp.Places, sp.Set.Name, sp.Set.Files); err == nil {
		return owners[f.Name]
	}
	return trustedpath.Owners{}
}

// loosePlaces reads a places record's absolute paths by file name, keeping
// what it can read of a record that names only some of the set's files.
func loosePlaces(places string) map[string]string {
	out := map[string]string{}
	data, err := os.ReadFile(places)
	if err != nil {
		return out
	}
	scanner := bufio.NewScanner(bytes.NewReader(data))
	for scanner.Scan() {
		fields := strings.Split(scanner.Text(), "\t")
		if len(fields) == 3 && filepath.IsAbs(fields[1]) && out[fields[0]] == "" {
			out[fields[0]] = fields[1]
		}
	}
	return out
}

// refuser is a store that applies its own rule to bytes a reader refused:
// the archive moves a content-name entry aside (DL-R44).
type refuser interface {
	Refused(storage.Ref, error)
}

// lendArchived fills f's section from the archive's reference, lends it to
// the engine and returns its URI. Bytes whose digest differs are the
// archive's to set aside; the file then has no source here, and the load
// fails until it is placed or downloaded.
func (m *ModelMemory) lendArchived(ctx context.Context, t *torchProcess, f VideoModelFile, ref storage.Ref) (string, error) {
	archive := t.engine.Archive
	uri, err := m.lendFrom(ctx, t, f, archive, ref)
	if errors.Is(err, modelfiles.ErrDigest) {
		if r, ok := archive.(refuser); ok {
			r.Refused(ref, err)
		}
	}
	return uri, err
}

// restoreLeft decodes again, from its admitted package in OA's model store,
// each file of sp missing where the places record names it (provider kit
// INF-MP16, "A plain file that left"). It reports whether any was restored.
// A file whose package is gone or failed a proof is left missing.
func (e TorchEngine) restoreLeft(ctx context.Context, sp TorchSetPlace) bool {
	if e.Packages == nil {
		return false
	}
	restored := false
	where := loosePlaces(sp.Places)
	for _, f := range sp.Set.Files {
		p := where[f.Name]
		if p == "" {
			continue
		}
		if _, err := os.Lstat(p); !errors.Is(err, fs.ErrNotExist) {
			continue
		}
		// The set is held again and proved where it lies, so the restore's
		// own handle is let go at once.
		if pinned, err := e.Packages.RestorePlain(ctx, "sha256:"+f.SHA256, p, f.Size, "the PyTorch engine"); err == nil {
			//unchecked: closing the restore's read-only handle; the hold that follows opens the file again
			pinned.Close()
			restored = true
		}
	}
	return restored
}

// tellLeft writes one line for each file of sp missing where the places
// record names it while nothing else serves it: the person downloads the
// model again.
func (e TorchEngine) tellLeft(sp TorchSetPlace) {
	where := loosePlaces(sp.Places)
	for _, f := range sp.Set.Files {
		p := where[f.Name]
		if p == "" {
			continue
		}
		if _, err := os.Lstat(p); errors.Is(err, fs.ErrNotExist) {
			log.Printf("pytorch: %s %s is missing where it was placed, and neither its package nor the download archive serves it; download the model again",
				sp.Set.Name, f.Role)
		}
	}
}

// provedPlaced holds placed files as LaunchPlaced does and waits for a
// proof that runs alongside, for the engine's own program files, which run
// as code.
func provedPlaced(ctx context.Context, files *programfiles.Verifier, name string, placed []programfiles.Placed, record string) (*programfiles.Hold, error) {
	hold, err := files.LaunchPlaced(ctx, name, placed, record)
	if err != nil {
		return nil, err
	}
	if err := hold.Proved(ctx); err != nil {
		//unchecked: the proof's error is the refusal; a failed close leaves only read-shared handles
		hold.Release()
		return nil, err
	}
	return hold, nil
}
