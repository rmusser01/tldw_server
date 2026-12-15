//go:build !unix

package acp

import "os/exec"

// Keep exec.CommandContext's direct-child cancellation on non-Unix systems.
func configureTerminalProcess(_ *exec.Cmd) {}
