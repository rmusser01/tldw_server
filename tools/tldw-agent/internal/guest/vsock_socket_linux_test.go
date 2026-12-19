//go:build linux

package guest

import (
	"context"
	"errors"
	"os"
	"syscall"
	"testing"
	"time"
)

// Check the Linux readiness wait without a hypervisor or an external peer.
func TestWaitVSockConnect(t *testing.T) {
	t.Run("writable", func(t *testing.T) {
		pair, err := syscall.Socketpair(syscall.AF_UNIX, syscall.SOCK_STREAM|syscall.SOCK_NONBLOCK, 0)
		if err != nil {
			t.Fatal(err)
		}
		defer syscall.Close(pair[0])
		defer syscall.Close(pair[1])
		ctx, cancel := context.WithTimeout(context.Background(), time.Second)
		defer cancel()
		if err := waitVSockConnect(ctx, pair[0]); err != nil {
			t.Fatal(err)
		}
	})
	t.Run("pending", func(t *testing.T) {
		// A read end never becomes writable. Keep the write end open to avoid a hangup.
		r, w, err := os.Pipe()
		if err != nil {
			t.Fatal(err)
		}
		defer r.Close()
		defer w.Close()
		ctx, cancel := context.WithTimeout(context.Background(), 50*time.Millisecond)
		defer cancel()
		if err := waitVSockConnect(ctx, int(r.Fd())); !errors.Is(err, context.DeadlineExceeded) {
			t.Fatalf("got %v, want deadline", err)
		}
	})
}
