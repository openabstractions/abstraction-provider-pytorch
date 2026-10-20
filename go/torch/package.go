package torch

import (
	"context"
	"errors"
	"log"

	"github.com/openabstractions/abstraction-provider-kit/go/modelfiles"
)

// errNoPackage: OA's model store holds no admitted package of the file the
// engine asks for, or the provider loads through no store. The file is
// lent from where it is held; the store's loader logged why.
var errNoPackage = errors.New("no admitted package")

// lendPackaged lends f to the running engine from its admitted package in
// OA's model store (provider kit INF-MP17; rulings 2026-11-22 §2). The
// package is filled into a section with no hash on the way and lent at
// once; its proof runs after the loan at idle priority and reports a proven
// fill to the catalogue. A proof that finds other bytes stops the engine,
// so its next load fills from the plain file (amended A4: borrowers restart
// on the repaired holding). A STORED entry is filled as well: the engine
// takes a model file's bytes at offset zero alone, so a file-fd loan of the
// entry's region waits for an engine that reads one.
func (m *ModelMemory) lendPackaged(ctx context.Context, t *torchProcess, f VideoModelFile) (string, error) {
	packages := t.engine.Packages
	if m == nil || packages == nil {
		return "", errNoPackage
	}
	if t.process == nil || t.process.owned == nil || t.conn == nil {
		return "", errors.New("no running engine to lend to")
	}
	object := "sha256:" + f.SHA256
	r, ok := packages.Package(object)
	if !ok {
		return "", errNoPackage
	}
	owned, pid, process := t.process.owned, t.conn.pid, t.process
	return m.lendSection(ctx, f, func(ctx context.Context, release func()) (*modelfiles.Section, error) {
		// The section is counted at the pinned size: a package whose
		// object has another length is refused before a section exists.
		s, report, err := packages.Fill(ctx, r, object, f.Size, release)
		if err == nil {
			log.Printf("pytorch: %s is filled from its package (%s decodes it: %s); its proof runs after the loan",
				f.Name, report.Decision.Chosen, report.Decision.Reason)
		}
		return s, err
	}, func(s *modelfiles.Section) {
		packages.Prove(s, r, func(err error) {
			log.Printf("pytorch: the engine stops: %s from its package failed its proof (%v); its next load fills from the plain file", f.Name, err)
			process.stop(stopWithin)
		})
	}, func(h uintptr, access uint32) (uintptr, error) { return owned.LendHandle(h, access, pid) }, process.exited)
}

// recordHandleReads records each model file of sp, held and proved at
// finals, as read by its path in OA's catalogue when the engine has no
// sections: it reads the held plain file through a handle, so that file
// stays and no package of it is built (provider kit INF-MP16, INF-MP17).
func (e TorchEngine) recordHandleReads(sp TorchSetPlace, finals []string) {
	if e.Memory.sections() || e.Packages == nil || len(finals) != len(sp.Set.Files) {
		return
	}
	for i, f := range sp.Set.Files {
		e.Packages.ReadsByPath("sha256:"+f.SHA256, finals[i], f.Size, "the PyTorch engine without sections")
	}
}
