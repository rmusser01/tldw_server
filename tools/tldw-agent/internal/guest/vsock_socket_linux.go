//go:build linux

package guest

import (
	"context"
	"fmt"
	"io"
	"os"
	"syscall"
	"unsafe"
)

const (
	// Linux UAPI AF_VSOCK is absent from Go's frozen syscall package on amd64.
	afVSock       = 40
	vmAddrCIDHost = 2
)

type rawSockaddrVM struct {
	Family    uint16
	Reserved1 uint16
	Port      uint32
	CID       uint32
	Zero      [4]byte
}

func dialVSockConnection(ctx context.Context, port uint32) (io.ReadWriteCloser, error) {
	if ctx.Err() != nil {
		return nil, ctx.Err()
	}

	fd, err := syscall.Socket(afVSock, syscall.SOCK_STREAM|syscall.SOCK_NONBLOCK|syscall.SOCK_CLOEXEC, 0)
	if err != nil {
		return nil, fmt.Errorf("create vsock socket: %w", err)
	}

	addr := rawSockaddrVM{
		Family: afVSock,
		Port:   port,
		CID:    vmAddrCIDHost,
	}

	_, _, errno := syscall.Syscall(
		syscall.SYS_CONNECT,
		uintptr(fd),
		uintptr(unsafe.Pointer(&addr)),
		unsafe.Sizeof(addr),
	)
	switch errno {
	case 0:
	case syscall.EINPROGRESS:
		err = waitVSockConnect(ctx, fd)
	default:
		err = os.NewSyscallError("connect", errno)
	}
	if err != nil {
		_ = syscall.Close(fd)
		return nil, err
	}

	return os.NewFile(uintptr(fd), fmt.Sprintf("vsock:%d", port)), nil
}

// A nonblocking connect becomes writable on success or failure. Poll in
// short intervals so cancellation never races Close against a reused fd.
func waitVSockConnect(ctx context.Context, fd int) error {
	poll, err := syscall.EpollCreate1(syscall.EPOLL_CLOEXEC)
	if err != nil {
		return os.NewSyscallError("epoll_create1", err)
	}
	defer syscall.Close(poll)
	event := syscall.EpollEvent{Events: syscall.EPOLLOUT, Fd: int32(fd)}
	if err := syscall.EpollCtl(poll, syscall.EPOLL_CTL_ADD, fd, &event); err != nil {
		return os.NewSyscallError("epoll_ctl", err)
	}
	events := make([]syscall.EpollEvent, 1)
	for {
		if err := ctx.Err(); err != nil {
			return err
		}
		n, err := syscall.EpollWait(poll, events, 25)
		if err == syscall.EINTR {
			continue
		}
		if err != nil {
			return os.NewSyscallError("epoll_wait", err)
		}
		if n == 0 {
			continue
		}
		code, err := syscall.GetsockoptInt(fd, syscall.SOL_SOCKET, syscall.SO_ERROR)
		if err != nil {
			return os.NewSyscallError("getsockopt", err)
		}
		if code != 0 {
			return os.NewSyscallError("connect", syscall.Errno(code))
		}
		return ctx.Err()
	}
}
