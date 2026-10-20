//go:build !windows

package torch

import "syscall"

// peekDamaged reads no notice ahead here: only the Windows engine borrows.
func peekDamaged(int64) bool { return false }

// closeLent closes this process's copy of a descriptor a loan placed here.
func closeLent(h int64) {
	if h > 0 {
		//unchecked: this process's copy; the engine holds its own
		syscall.Close(int(h))
	}
}
