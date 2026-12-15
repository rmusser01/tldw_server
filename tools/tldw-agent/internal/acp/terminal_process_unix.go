//go:build unix

package acp

import (
	"os/exec"
	"syscall"
)

// A shell can wait on an external command that still holds the terminal pipes.
// Stop the whole job on cancellation, even when the shell did not exec it.
func configureTerminalProcess(cmd *exec.Cmd) {
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	cmd.Cancel = func() error {
		if err := cmd.Process.Signal(syscall.Signal(0)); err != nil {
			return err
		}
		if err := syscall.Kill(-cmd.Process.Pid, syscall.SIGKILL); err != nil {
			return cmd.Process.Kill()
		}
		return nil
	}
}
