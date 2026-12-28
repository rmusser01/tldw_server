package guest

import (
	"bufio"
	"bytes"
	"encoding/json"
	"errors"
	"io"

	"github.com/tldw/tldw-agent/internal/framing"
)

type requestEnvelope struct {
	ProtocolVersion string `json:"protocol_version"`
	RequestID       string `json:"request_id"`
	Type            string `json:"type"`
}

func (s *Server) ServeStream(reader io.Reader, writer io.Writer) error {
	bufferedReader := bufio.NewReader(reader)
	for {
		line, err := framing.ReadLine(bufferedReader)
		if err != nil && !errors.Is(err, io.EOF) {
			return err
		}

		payload := bytes.TrimSpace(line)
		if len(payload) == 0 {
			if errors.Is(err, io.EOF) {
				return nil
			}
			continue
		}

		response, handleErr := s.handleMessage(payload)
		if handleErr != nil {
			return handleErr
		}
		if writeErr := framing.WriteLine(writer, response, maxGuestFrameBytes); writeErr != nil {
			return writeErr
		}

		if errors.Is(err, io.EOF) {
			return nil
		}
	}
}

func (s *Server) handleMessage(payload []byte) ([]byte, error) {
	response, err := s.dispatchMessage(payload)
	if !errors.Is(err, framing.ErrTooLarge) {
		return response, err
	}
	var envelope requestEnvelope
	if err := json.Unmarshal(payload, &envelope); err != nil {
		return nil, err
	}
	failure := &ErrorResponse{ProtocolVersion: ProtocolVersion, RequestID: envelope.RequestID, ErrorCode: "response_too_large", Message: "guest response exceeds maximum frame size"}
	if response, err := encodeMessage(failure); err == nil {
		return response, nil
	}
	failure.RequestID = ""
	return encodeMessage(failure)
}

func (s *Server) dispatchMessage(payload []byte) ([]byte, error) {
	var envelope requestEnvelope
	if err := json.Unmarshal(payload, &envelope); err != nil {
		return encodeMessage(&ErrorResponse{
			ProtocolVersion: ProtocolVersion,
			ErrorCode:       "invalid_request",
			Message:         "invalid JSON request",
		})
	}
	if envelope.ProtocolVersion != ProtocolVersion {
		return encodeMessage(&ErrorResponse{
			ProtocolVersion: ProtocolVersion,
			RequestID:       envelope.RequestID,
			ErrorCode:       "protocol_mismatch",
			Message:         "unsupported guest protocol version",
		})
	}

	switch envelope.Type {
	case "handshake":
		var request HandshakeRequest
		if err := json.Unmarshal(payload, &request); err != nil {
			return encodeMessage(&ErrorResponse{
				ProtocolVersion: ProtocolVersion,
				RequestID:       envelope.RequestID,
				ErrorCode:       "invalid_request",
				Message:         "invalid handshake request",
			})
		}
		return encodeMessage(s.Handshake(request))
	case "ready":
		var request ReadyRequest
		if err := json.Unmarshal(payload, &request); err != nil {
			return encodeMessage(&ErrorResponse{
				ProtocolVersion: ProtocolVersion,
				RequestID:       envelope.RequestID,
				ErrorCode:       "invalid_request",
				Message:         "invalid ready request",
			})
		}
		return encodeMessage(s.Ready(request))
	case "heartbeat":
		var request HeartbeatRequest
		if err := json.Unmarshal(payload, &request); err != nil {
			return encodeMessage(&ErrorResponse{
				ProtocolVersion: ProtocolVersion,
				RequestID:       envelope.RequestID,
				ErrorCode:       "invalid_request",
				Message:         "invalid heartbeat request",
			})
		}
		return encodeMessage(s.Heartbeat(request))
	case "reconnect":
		var request ReconnectRequest
		if err := json.Unmarshal(payload, &request); err != nil {
			return encodeMessage(&ErrorResponse{
				ProtocolVersion: ProtocolVersion,
				RequestID:       envelope.RequestID,
				ErrorCode:       "invalid_request",
				Message:         "invalid reconnect request",
			})
		}
		return encodeMessage(s.Reconnect(request))
	case "exec":
		var request ExecRequest
		if err := json.Unmarshal(payload, &request); err != nil {
			return encodeMessage(&ErrorResponse{
				ProtocolVersion: ProtocolVersion,
				RequestID:       envelope.RequestID,
				ErrorCode:       "invalid_request",
				Message:         "invalid exec request",
			})
		}
		response, execErr := s.Exec(request)
		if execErr != nil {
			return encodeMessage(execErr)
		}
		outputLimit := maxGuestOutputBytes
		if request.MaxOutputBytes != nil {
			outputLimit = *request.MaxOutputBytes
		}
		return encodeMessageWithLimit(response, framing.ControlBytes+6*outputLimit)
	default:
		return encodeMessage(&ErrorResponse{
			ProtocolVersion: ProtocolVersion,
			RequestID:       envelope.RequestID,
			ErrorCode:       "invalid_request",
			Message:         "unsupported request type",
		})
	}
}

// JSON may use six bytes for one raw control byte. Keep room for metadata.
const maxGuestFrameBytes = framing.ControlBytes + 6*maxGuestOutputBytes

func encodeMessage(value any) ([]byte, error) {
	limit := framing.ControlBytes
	if _, ok := value.(*ExecResponse); ok {
		limit = maxGuestFrameBytes
	}
	return encodeMessageWithLimit(value, limit)
}

func encodeMessageWithLimit(value any, limit int) ([]byte, error) {
	payload, err := json.Marshal(value)
	if err != nil || len(payload) > limit {
		return nil, framing.ErrTooLarge
	}
	return payload, nil
}
