package torch

import (
	"context"
	"errors"
	"fmt"
	"log"
	"sync"

	"github.com/openabstractions/abstraction-provider-kit/go/modelbytes"
	"github.com/openabstractions/abstraction-provider-kit/go/modelfiles"
	storage "github.com/openabstractions/abstraction-storage/go"
	lend2 "github.com/openabstractions/abstraction-storage/go/abstraction/storage/lend2"
)

// ModelMemory lends each model file to an engine in its sandbox as a sealed
// memory section OA filled from the held file and proved (provider kit
// INF-MS9, KIT-MB1..KIT-MB4). The engine maps the section through the model
// bytes receiver, copies the tensors to the device and releases it; the
// lease's end frees the section.
type ModelMemory struct {
	// Records proves a later fill of the same file by OA's span record
	// (INF-MS7); nil hashes every fill whole.
	Records *modelfiles.SpanRecords
	// Hold takes the abstraction.resource holding of n bytes of memory the
	// section is charged to, and returns its release, which the kit calls
	// once when the section is freed. nil counts nothing.
	Hold func(n int64) (release func(), err error)
	// Lender is model residency's lend@2 client, asked for each file by
	// its digest; nil borrows nothing.
	Lender lend2.Lending
	// FileOnly makes no section of this provider's own: a file the lender
	// does not lend reaches the engine as its file's handle. A machine
	// with a discrete card borrows this way.
	FileOnly bool

	mu      sync.Mutex
	section *sectionFlight
	// damaged are the digests whose loan the lender ended as damaged:
	// this provider reads them itself from then on.
	damaged map[string]bool
	// checked are the digests handed to the damage report once for a
	// release before the lender's proof ended.
	checked map[string]bool
}

// sectionFlight owns the next fill until the engine's loan is ended. A
// separate package proof can still hold and account for the section.
type sectionFlight struct {
	done chan struct{}
	err  error
}

var errSectionReleaseUnconfirmed = errors.New("pytorch: model section release unconfirmed")

func sectionLoadInterrupted(err error) bool {
	return errors.Is(err, errSectionReleaseUnconfirmed) || errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded)
}

// pipeWriteAccess is FILE_GENERIC_WRITE, what the engine's copy of a lease
// pipe end may do; the engine only closes it.
const pipeWriteAccess = 0x120116

// heldFile is the held model file as a storage store of one object: the
// located reference a fill takes (INF-MS9).
type heldFile struct {
	path, digest string
	size         int64
}

func (h heldFile) Name() string { return "pytorch-held" }
func (h heldFile) Find(digest string) (storage.Ref, bool) {
	return storage.NewRef(h.Name(), h.digest, h.path, h.size), digest == h.digest
}
func (h heldFile) Place(string, int64) (storage.Ref, error) {
	return storage.Ref{}, storage.ErrReadOnly
}
func (h heldFile) Path(r storage.Ref) string { return storage.Locator(r) }

// pendingLend is one model file a loading set's engine may ask for.
type pendingLend struct {
	// ctx is the context of the load that sent the file: the loading
	// caller's, which bounds its fill.
	ctx   context.Context
	file  VideoModelFile
	final string
	// ref is the archive's reference when the archive serves the file.
	ref storage.Ref
	// placed is where the places record names a file its package serves,
	// for a plain file decoded again when its section is refused.
	placed string
}

// await records that set's engine may ask for f, held at final, within ctx,
// the loading caller's context.
func (t *torchProcess) await(ctx context.Context, set string, f VideoModelFile, final string, ref storage.Ref, placed string) {
	t.mu.Lock()
	defer t.mu.Unlock()
	if t.pending == nil {
		t.pending = map[string]map[string]pendingLend{}
	}
	if t.pending[set] == nil {
		t.pending[set] = map[string]pendingLend{}
	}
	t.pending[set][f.Role] = pendingLend{ctx: ctx, file: f, final: final, ref: ref, placed: placed}
}

// answerNeed lends the model file of role the engine's load of set asks for,
// once: a section OA fills now, or the file's handle when the section cannot
// be made. A role not awaited, or a second ask, is answered without a URI,
// which fails the load.
func (t *torchProcess) answerNeed(set, role string) {
	t.mu.Lock()
	p, ok := t.pending[set][role]
	delete(t.pending[set], role)
	t.mu.Unlock()
	answer := map[string]any{"op": "lent", "set": set, "role": role}
	if ok && p.ref.Digest != "" {
		if uri, err := t.engine.Memory.lendArchived(p.ctx, t, p.file, p.ref); err == nil {
			answer["uri"] = uri
		} else {
			// The archive's folder never reaches a log line: the error
			// is named by its class alone.
			log.Printf("pytorch: %s could not be filled from the archive: %s", p.file.Role, archiveFailure(err))
		}
	} else if ok {
		uri, err := t.lendModel(p.ctx, p.file, p.final)
		if err != nil && !sectionLoadInterrupted(err) && p.final == "" && p.placed != "" {
			// Its package's section was refused and its plain file left:
			// the plain file is decoded again where it was placed and lent
			// as its file (provider kit INF-MP16).
			log.Printf("pytorch: %s: its package's section was not made (%v); its plain file is decoded again", p.file.Name, err)
			uri, err = t.lendRestored(p.ctx, p.file, p.placed)
		}
		if err == nil {
			answer["uri"] = uri
		} else {
			log.Printf("pytorch: %s could not be lent to the engine: %v", p.file.Name, err)
		}
	}
	//unchecked: the pipe or the owned process's confirmed exit settles any loan.
	t.conn.send(answer, nil)
}

// lend lends f to the running engine and returns the URI the engine maps:
// the memory model residency already holds for it when the lender lends
// it, else a section filled from its package or from the held file final
// within ctx, with a lease pipe end.
func (m *ModelMemory) lend(ctx context.Context, t *torchProcess, f VideoModelFile, final string) (string, error) {
	var dup func(h uintptr, access uint32) (uintptr, error)
	var exited <-chan struct{}
	if t.process != nil && t.process.owned != nil && t.conn != nil {
		owned, pid := t.process.owned, t.conn.pid
		dup = func(h uintptr, access uint32) (uintptr, error) { return owned.LendHandle(h, access, pid) }
		exited = t.process.exited
	}
	lost := func(stop bool) { t.lenderDamaged(f, final, stop) }
	return m.borrowOr(ctx, f, dup, exited, lost, func() (string, error) {
		if m.FileOnly {
			return t.lendFile(f, final)
		}
		return m.lendOwn(ctx, t, f, final)
	})
}

// sections reports whether m fills sections of its own: the archive and
// packages reach the engine only through one.
func (m *ModelMemory) sections() bool { return m != nil && !m.FileOnly }

// borrowOr lends f through dup from model residency's loan, and calls own
// when nothing is lent: no lender, a refusal, a lender that ended or does
// not answer. Only the end of ctx stops the load. lost hears the lender's
// later notice, as borrowTo tells.
func (m *ModelMemory) borrowOr(ctx context.Context, f VideoModelFile, dup func(h uintptr, access uint32) (uintptr, error), exited <-chan struct{}, lost func(stop bool), own func() (string, error)) (string, error) {
	if dup != nil {
		uri, err := m.borrowTo(ctx, f, dup, exited, lost)
		if err == nil {
			return uri, nil
		}
		if stopped := ctx.Err(); stopped != nil {
			return "", stopped
		}
		if !errors.Is(err, errNoBorrow) {
			log.Printf("pytorch: %s is read by this provider: model residency did not lend it: %v", f.Name, err)
		}
	}
	return own()
}

// lendOwn fills f's section from its package or from the held file final
// within ctx, lends it and a lease pipe end to the running engine, and
// returns the URI the engine maps.
func (m *ModelMemory) lendOwn(ctx context.Context, t *torchProcess, f VideoModelFile, final string) (string, error) {
	if uri, err := m.lendPackaged(ctx, t, f); err == nil {
		return uri, nil
	} else if sectionLoadInterrupted(err) {
		return "", err
	} else if !errors.Is(err, errNoPackage) {
		log.Printf("pytorch: %s is lent from its plain file: its package did not load: %v", f.Name, err)
	}
	store := heldFile{path: final, digest: "sha256:" + f.SHA256, size: f.Size}
	ref, _ := store.Find(store.digest)
	return m.lendFrom(ctx, t, f, store, ref)
}

// lendFrom fills f's section from ref, a located reference store issued,
// and lends it to the running engine.
func (m *ModelMemory) lendFrom(ctx context.Context, t *torchProcess, f VideoModelFile, store storage.Store, ref storage.Ref) (string, error) {
	if t.process == nil || t.process.owned == nil || t.conn == nil {
		return "", errors.New("no running engine to lend to")
	}
	owned, pid := t.process.owned, t.conn.pid
	return m.lendTo(ctx, f, store, ref, func(h uintptr, access uint32) (uintptr, error) { return owned.LendHandle(h, access, pid) },
		t.process.exited)
}

// lendTo fills f's section from ref once the previous engine loan ends
// (KIT-MB4), and lends it and the lease pipe end through dup. The fill
// stops when ctx ends or the engine's confirmed exit closes exited.
func (m *ModelMemory) lendTo(ctx context.Context, f VideoModelFile, store storage.Store, ref storage.Ref,
	dup func(h uintptr, access uint32) (uintptr, error), exited <-chan struct{}) (string, error) {
	return m.lendSection(ctx, f, func(ctx context.Context, release func()) (*modelfiles.Section, error) {
		return modelfiles.FillRef(ctx, m.Records, store, ref, release)
	}, nil, dup, exited)
}

// untilExited is ctx ending also when exited closes, so a fill for an engine
// that has gone stops.
func untilExited(ctx context.Context, exited <-chan struct{}) (context.Context, context.CancelFunc) {
	ctx, cancel := context.WithCancel(ctx)
	if exited != nil {
		select {
		case <-exited:
			cancel()
			return ctx, cancel
		default:
		}
		go func() {
			select {
			case <-exited:
				cancel()
			case <-ctx.Done():
			}
		}()
	}
	return ctx, cancel
}

// lendSection waits for the previous engine loan under the original load
// context (KIT-MB4). fill releases its resource holding when the section is
// actually freed, which can be later if lent starts a package proof.
func (m *ModelMemory) lendSection(ctx context.Context, f VideoModelFile, fill func(ctx context.Context, release func()) (*modelfiles.Section, error),
	lent func(*modelfiles.Section), dup func(h uintptr, access uint32) (uintptr, error), exited <-chan struct{}) (string, error) {
	flight, err := m.beginSection(ctx, exited)
	if err != nil {
		return "", err
	}
	ctx, stop := untilExited(ctx, exited)
	defer stop()
	watching := false
	defer func() {
		if !watching {
			m.endSection(flight)
		}
	}()
	if err := ctx.Err(); err != nil {
		return "", err
	}
	var release func()
	if m.Hold != nil {
		r, err := m.Hold(f.Size)
		if err != nil {
			if stopped := ctx.Err(); stopped != nil {
				return "", stopped
			}
			return "", err
		}
		release = r
	}
	if err := ctx.Err(); err != nil {
		if release != nil {
			release()
		}
		return "", err
	}
	s, err := fill(ctx, release)
	if err != nil {
		return "", err
	}
	//unchecked: close ends the owner's use, leaving active loans held.
	defer s.Close()
	if err := ctx.Err(); err != nil {
		return "", err
	}
	pipe, err := newSectionPipe()
	if err != nil {
		return "", err
	}
	if lent != nil {
		lent(s)
	}
	loan, err := s.LendTo(dup)
	if err != nil {
		//unchecked: no copy of either pipe end was sent.
		pipe.closeReader()
		pipe.closeWriter()
		return "", err
	}
	end, err := dup(pipe.writerHandle(), pipeWriteAccess)
	closeErr := pipe.closeWriter()
	err = errors.Join(err, closeErr)
	watching = true
	if err != nil {
		//unchecked: this endpoint cannot prove an uncompleted transfer.
		pipe.closeReader()
		return "", m.sectionTransferFailed(flight, loan, exited, err)
	}
	u, err := loan.URI(end)
	if err != nil {
		//unchecked: this endpoint cannot prove an uncompleted transfer.
		pipe.closeReader()
		return "", m.sectionTransferFailed(flight, loan, exited, err)
	}
	go m.observeSectionRelease(flight, loan, pipe, exited)
	return u.String(), nil
}

// beginSection reserves the fill under the same lock that checks the last
// loan. Waiting needs only the pending flight and the caller's context.
func (m *ModelMemory) beginSection(ctx context.Context, exited <-chan struct{}) (*sectionFlight, error) {
	for {
		m.mu.Lock()
		if err := ctx.Err(); err != nil {
			m.mu.Unlock()
			return nil, err
		}
		select {
		case <-exited:
			m.mu.Unlock()
			return nil, context.Canceled
		default:
		}
		prev := m.section
		if prev == nil {
			flight := &sectionFlight{done: make(chan struct{})}
			m.section = flight
			m.mu.Unlock()
			return flight, nil
		}
		m.mu.Unlock()
		select {
		case <-ctx.Done():
			return nil, ctx.Err()
		case <-exited:
			return nil, context.Canceled
		case <-prev.done:
			if prev.err != nil {
				return nil, prev.err
			}
		}
	}
}

func (m *ModelMemory) endSection(flight *sectionFlight) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.section = nil
	if flight.err == nil {
		close(flight.done)
	}
}

func (m *ModelMemory) failSection(flight *sectionFlight, cause error) error {
	err := fmt.Errorf("%w: %w", errSectionReleaseUnconfirmed, cause)
	m.mu.Lock()
	flight.err = err
	close(flight.done)
	m.mu.Unlock()
	return err
}

func (m *ModelMemory) sectionTransferFailed(flight *sectionFlight, loan *modelfiles.Loan, exited <-chan struct{}, cause error) error {
	err := m.failSection(flight, cause)
	if exited != nil {
		go m.endSectionAtExit(flight, loan, exited)
	}
	return err
}

func (m *ModelMemory) endSectionAtExit(flight *sectionFlight, loan *modelfiles.Loan, exited <-chan struct{}) {
	<-exited
	m.finishSectionLoan(flight, loan)
}

func (m *ModelMemory) finishSectionLoan(flight *sectionFlight, loan *modelfiles.Loan) {
	loan.End()
	m.endSection(flight)
}

// The observer owns both release proofs. A load's context bounds only that
// load; the previous engine's loan remains until EOF or its confirmed exit.
func (m *ModelMemory) observeSectionRelease(flight *sectionFlight, loan *modelfiles.Loan, pipe *sectionPipe, exited <-chan struct{}) {
	readErr := pipe.wait(exited)
	pipe.closeReader()
	if readErr != nil {
		log.Printf("%v", m.failSection(flight, readErr))
		if exited != nil {
			m.endSectionAtExit(flight, loan, exited)
		}
		return
	}
	m.finishSectionLoan(flight, loan)
}

// archiveFailure names why an archive fill failed without the folder the
// error may carry.
func archiveFailure(err error) string {
	switch {
	case errors.Is(err, errSectionReleaseUnconfirmed):
		return "an earlier section's release could not be confirmed"
	case errors.Is(err, modelfiles.ErrDigest):
		return "its bytes differ from the pinned SHA-256; the archive sets them aside"
	case errors.Is(err, modelfiles.ErrSource):
		return "its bytes could not be read"
	case errors.Is(err, modelfiles.ErrRequested):
		return "the archive no longer holds it"
	}
	return "the section could not be made"
}

// lendRestored decodes f's plain file again from its admitted package at
// placed, where the places record names it, and lends the restore's own
// handle to the file (provider kit INF-MP16, "A plain file that left"). The
// restore hashed every span and the whole object as it wrote the file, and
// that handle refuses other writers and is checked to hold the file the
// restore wrote. The catalogue records the file as read by path, so it
// stays. A file that came to stand at placed meanwhile is unproven here and
// is not lent; the next load proves it where it lies. The restore stops
// when the engine exits or ctx, the loading caller's context, ends.
func (t *torchProcess) lendRestored(ctx context.Context, f VideoModelFile, placed string) (string, error) {
	packages := t.engine.Packages
	if packages == nil {
		return "", errors.New("no model store to decode the plain file from")
	}
	if t.process == nil || t.process.owned == nil || t.conn == nil {
		return "", errors.New("no running engine to lend to")
	}
	ctx, cancel := untilExited(ctx, t.process.exited)
	defer cancel()
	pinned, err := packages.RestorePlain(ctx, "sha256:"+f.SHA256, placed, f.Size, "the PyTorch engine")
	if err != nil {
		return "", err
	}
	//unchecked: closing the provider's handle; the engine's duplicate keeps the file pinned
	defer pinned.Close()
	v, err := t.process.owned.LendTo(pinned, t.conn.pid)
	if err != nil {
		return "", err
	}
	return modelbytes.URI{Handle: uint64(v), Length: uint64(f.Size), SHA256: f.SHA256}.String(), nil
}
