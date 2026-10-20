//go:build windows

package torch

import (
	"errors"
	"fmt"
	"log"
	"runtime"
	"syscall"
	"unsafe"

	"golang.org/x/sys/windows"
)

// Move this private pipe owner into Provider Kit when a second provider needs it.
type sectionPipe struct {
	reader windows.Handle
	writer windows.Handle
	port   windows.Handle
}

func newSectionPipe() (*sectionPipe, error) {
	rootName, err := windows.NewNTUnicodeString(`\Device\NamedPipe\`)
	if err != nil {
		return nil, err
	}
	attrs := windows.OBJECT_ATTRIBUTES{ObjectName: rootName}
	attrs.Length = uint32(unsafe.Sizeof(attrs))
	var status windows.IO_STATUS_BLOCK
	var root windows.Handle
	if err := windows.NtCreateFile(&root, windows.SYNCHRONIZE|windows.GENERIC_READ, &attrs, &status, nil, 0,
		windows.FILE_SHARE_READ|windows.FILE_SHARE_WRITE, windows.FILE_OPEN, windows.FILE_SYNCHRONOUS_IO_NONALERT, 0, 0); err != nil {
		return nil, fmt.Errorf("pytorch: open pipe filesystem: %w", err)
	}
	//unchecked: release the filesystem directory handle owned by this call.
	defer windows.CloseHandle(root)

	// An empty name relative to the filesystem creates an anonymous instance.
	// The writer opens relative to the exact instance handle, also with an
	// empty name. Only these non-inheritable handles can reach the pair.
	attrs.RootDirectory = root
	attrs.ObjectName = &windows.NTUnicodeString{}
	const capacity = 4096
	const defaultPipeWait = -50 * 10_000 // 50 ms in 100 ns units, required by NPFS.
	wait := int64(defaultPipeWait)
	p := &sectionPipe{}
	if err := windows.NtCreateNamedPipeFile(&p.reader, windows.SYNCHRONIZE|windows.GENERIC_READ, &attrs, &status,
		windows.FILE_SHARE_WRITE, windows.FILE_CREATE, 0, windows.FILE_PIPE_BYTE_STREAM_TYPE,
		windows.FILE_PIPE_BYTE_STREAM_MODE, windows.FILE_PIPE_QUEUE_OPERATION, 1, capacity, capacity, &wait); err != nil {
		return nil, fmt.Errorf("pytorch: create anonymous section pipe: %w", err)
	}
	attrs.RootDirectory = p.reader
	writer, err := openSectionPipeWriter(&attrs)
	if err != nil {
		//unchecked: best effort close of the unopened pair's reader.
		p.closeReader()
		return nil, fmt.Errorf("pytorch: open anonymous section pipe writer: %w", err)
	}
	p.writer = writer
	// A private completion port makes cancellation independent of the thread
	// that submits the read.
	port, err := windows.CreateIoCompletionPort(p.reader, 0, 0, 1)
	if err != nil {
		//unchecked: best effort close of a pair without a read owner.
		p.closeReader()
		p.closeWriter()
		return nil, fmt.Errorf("pytorch: create section pipe completion port: %w", err)
	}
	p.port = port
	return p, nil
}

var ntOpenSectionPipeFile = windows.NewLazySystemDLL("ntdll.dll").NewProc("NtOpenFile")

func openSectionPipeWriter(attrs *windows.OBJECT_ATTRIBUTES) (windows.Handle, error) {
	if err := ntOpenSectionPipeFile.Find(); err != nil {
		return 0, err
	}
	var writer windows.Handle
	var status windows.IO_STATUS_BLOCK
	// NtOpenFile takes the held reader and empty name in attrs. The
	// synchronous open requires an explicit SYNCHRONIZE access bit.
	const access = windows.SYNCHRONIZE | windows.GENERIC_WRITE | windows.FILE_READ_ATTRIBUTES
	const options = windows.FILE_NON_DIRECTORY_FILE | windows.FILE_SYNCHRONOUS_IO_NONALERT
	result, _, _ := syscall.SyscallN(ntOpenSectionPipeFile.Addr(), uintptr(unsafe.Pointer(&writer)),
		access, uintptr(unsafe.Pointer(attrs)), uintptr(unsafe.Pointer(&status)), 0, options)
	if ntStatus := windows.NTStatus(result); ntStatus != windows.STATUS_SUCCESS {
		return 0, ntStatus
	}
	return writer, nil
}

func (p *sectionPipe) writerHandle() uintptr { return uintptr(p.writer) }

func (p *sectionPipe) closeWriter() error {
	if p.writer == 0 {
		return nil
	}
	writer := p.writer
	p.writer = 0
	return windows.CloseHandle(writer)
}

func (p *sectionPipe) closeReader() {
	if p.reader != 0 {
		//unchecked: the read owner has already joined any submitted operation.
		windows.CloseHandle(p.reader)
		p.reader = 0
	}
	if p.port != 0 {
		//unchecked: only this pair owns the completion port.
		windows.CloseHandle(p.port)
		p.port = 0
	}
}

type sectionPipeRead struct {
	op          windows.Overlapped
	buffer      [4096]byte
	transferred uint32
	pin         runtime.Pinner
}

func (p *sectionPipe) submitRead(exited <-chan struct{}) (*sectionPipeRead, error) {
	select {
	case <-exited:
		return nil, nil
	default:
	}
	read := &sectionPipeRead{}
	read.pin.Pin(read)
	err := windows.ReadFile(p.reader, read.buffer[:], &read.transferred, &read.op)
	if err != nil && !errors.Is(err, windows.ERROR_IO_PENDING) {
		read.pin.Unpin()
		return nil, err
	}
	return read, nil
}

func (p *sectionPipe) cancelRead(read *sectionPipeRead) {
	if err := windows.CancelIoEx(p.reader, &read.op); err != nil && !errors.Is(err, windows.ERROR_NOT_FOUND) {
		log.Printf("pytorch: could not cancel the section pipe read: %v", err)
	}
}

func (p *sectionPipe) joinRead(read *sectionPipeRead, exited <-chan struct{}) error {
	defer read.pin.Unpin()
	type completion struct {
		op  *windows.Overlapped
		err error
	}
	completed := make(chan completion)
	go func() {
		var bytes uint32
		var key uintptr
		var op *windows.Overlapped
		err := windows.GetQueuedCompletionStatus(p.port, &bytes, &key, &op, windows.INFINITE)
		completed <- completion{op, err}
	}()
	var result completion
	select {
	case result = <-completed:
	case <-exited:
		// Only the already-submitted operation can be canceled here.
		p.cancelRead(read)
		result = <-completed
	}
	if result.op == &read.op {
		return result.err
	}
	// A wait failure returned no completion. Drain the kernel's request
	// before returning the original failure and releasing its memory.
	p.cancelRead(read)
	var bytes uint32
	return errors.Join(errors.New("pytorch: missing section pipe completion"), result.err,
		windows.GetOverlappedResult(p.reader, &read.op, &bytes, true))
}

func (p *sectionPipe) wait(exited <-chan struct{}) error {
	for {
		read, err := p.submitRead(exited)
		if read != nil {
			err = p.joinRead(read, exited)
		}
		select {
		case <-exited:
			return nil
		default:
		}
		if errors.Is(err, windows.ERROR_BROKEN_PIPE) {
			return nil
		}
		if err != nil {
			return err
		}
		// Even a zero-length write can complete a read successfully.
	}
}
