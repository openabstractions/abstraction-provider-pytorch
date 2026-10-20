//go:build windows

package torch

import (
	"unsafe"

	"github.com/openabstractions/abstraction-provider-kit/go/residency"
	"golang.org/x/sys/windows"
)

var peekNamedPipe = windows.NewLazySystemDLL("kernel32.dll").NewProc("PeekNamedPipe")

// peekDamaged reports whether the lender's end notice, read end ended,
// already holds the damaged cause, without taking its bytes.
func peekDamaged(ended int64) bool {
	if ended == 0 {
		return false
	}
	var b [16]byte
	var n uint32
	if ok, _, _ := peekNamedPipe.Call(uintptr(ended), uintptr(unsafe.Pointer(&b[0])), uintptr(len(b)), uintptr(unsafe.Pointer(&n)), 0, 0); ok == 0 {
		return false
	}
	return residency.NoticeDamaged(b[:n])
}

// closeLent closes this process's copy of a handle a loan placed here.
func closeLent(h int64) {
	if h != 0 {
		//unchecked: this process's copy; the engine holds its own
		windows.CloseHandle(windows.Handle(h))
	}
}
