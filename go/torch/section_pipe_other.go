//go:build !windows

package torch

import "errors"

// The provider's memory sections are available on Windows.
type sectionPipe struct{}

func newSectionPipe() (*sectionPipe, error)      { return nil, errors.ErrUnsupported }
func (*sectionPipe) writerHandle() uintptr       { return 0 }
func (*sectionPipe) closeWriter() error          { return errors.ErrUnsupported }
func (*sectionPipe) closeReader()                {}
func (*sectionPipe) wait(<-chan struct{}) error  { return errors.ErrUnsupported }
