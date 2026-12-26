package acp

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"reflect"
	"sync"
	"sync/atomic"
)

type RequestHandler func(msg *RPCMessage) (*RPCResponse, error)
type NotificationHandler func(msg *RPCMessage)

var ErrConnectionClosed = errors.New("acp connection closed")

const defaultMaxConcurrentRequests = 64

// Conn manages JSON-RPC communication over ACP stdio framing.
type Conn struct {
	reader *bufio.Reader
	input  io.Closer
	writer io.Writer

	writeMu sync.Mutex

	pending           map[string]chan *RPCMessage
	responseObservers map[string]func()
	pendingMu         sync.Mutex
	nextID            int64
	closeErr          atomic.Value
	closeOnce         sync.Once
	lifetime          context.Context
	closeLifetime     context.CancelFunc

	handlerMu    sync.RWMutex
	handler      RequestHandler
	notification NotificationHandler
	reqSem       chan struct{}
	cancelSem    chan struct{}
}

// NewConn takes ownership of the transport. Blocking endpoints must implement
// io.Closer so a failure in either direction can interrupt the other.
func NewConn(r io.Reader, w io.Writer) *Conn {
	input, _ := r.(io.Closer)
	lifetime, closeLifetime := context.WithCancel(context.Background())
	return &Conn{
		input:             input,
		reader:            bufio.NewReader(r),
		writer:            w,
		pending:           make(map[string]chan *RPCMessage),
		responseObservers: make(map[string]func()),
		lifetime:          lifetime,
		closeLifetime:     closeLifetime,
		reqSem:            make(chan struct{}, defaultMaxConcurrentRequests),
		cancelSem:         make(chan struct{}, 8),
	}
}

// SetMaxConcurrentRequests bounds concurrent in-flight request handlers on this connection.
func (c *Conn) SetMaxConcurrentRequests(limit int) {
	if limit < 1 {
		limit = 1
	}
	c.handlerMu.Lock()
	c.reqSem = make(chan struct{}, limit)
	c.handlerMu.Unlock()
}

// SetHandler registers a request handler.
func (c *Conn) SetHandler(handler RequestHandler) {
	c.handlerMu.Lock()
	c.handler = handler
	c.handlerMu.Unlock()
}

// SetNotificationHandler registers a notification handler.
func (c *Conn) SetNotificationHandler(handler NotificationHandler) {
	c.handlerMu.Lock()
	c.notification = handler
	c.handlerMu.Unlock()
}

// Run starts the read loop and blocks until EOF or error.
func (c *Conn) Run() (err error) {
	// The first transport failure wins, including an asynchronous worker write
	// that interrupts the read below. A clean EOF is normal for Run.
	defer func() {
		c.markClosed(err)
		err = c.closeErr.Load().(error)
		if err == io.EOF {
			err = nil
		}
	}()
	for {
		payload, err := ReadLineMessage(c.reader)
		if err != nil {
			return err
		}
		select {
		case <-c.lifetime.Done():
			return nil
		default:
		}
		var msg RPCMessage
		if err := json.Unmarshal(payload, &msg); err != nil {
			return fmt.Errorf("unmarshal message: %w", err)
		}

		if msg.Method != "" {
			if len(msg.ID) == 0 || string(msg.ID) == "null" {
				c.handlerMu.RLock()
				notify := c.notification
				c.handlerMu.RUnlock()
				if notify != nil {
					notify(&msg)
				}
				continue
			}

			c.handlerMu.RLock()
			sem := c.reqSem
			c.handlerMu.RUnlock()
			overload := "runner overloaded"
			if msg.Method == "session/cancel" {
				sem = c.cancelSem
				overload = "cancel queue overloaded"
			}
			select {
			case sem <- struct{}{}:
				msgCopy := msg
				go func(req RPCMessage, slot chan struct{}) {
					defer func() { <-slot }()
					resp, err := c.handleRequest(&req)
					if err != nil {
						resp = NewErrorResponse(req.ID, ErrInternal, err.Error())
					}
					if resp != nil {
						if err := c.SendResponse(resp); err != nil && !errors.Is(err, ErrConnectionClosed) {
							fallback := NewErrorResponse(req.ID, ErrInternal, err.Error())
							_ = c.SendResponse(fallback)
						}
					}
				}(msgCopy, sem)
			default:
				overloadResp := NewErrorResponse(msg.ID, ErrOverloaded, overload)
				if err := c.SendResponse(overloadResp); err != nil && errors.Is(err, ErrConnectionClosed) {
					return err
				}
			}
			continue
		}

		if len(msg.ID) > 0 {
			c.deliverResponse(&msg)
		}
	}
}

// Call sends a request and waits for a response.
func (c *Conn) Call(ctx context.Context, method string, params interface{}) (*RPCMessage, error) {
	var rawParams json.RawMessage
	if params != nil {
		data, err := json.Marshal(params)
		if err != nil {
			return nil, fmt.Errorf("marshal params: %w", err)
		}
		rawParams = data
	}
	return c.CallRaw(ctx, method, rawParams)
}

// CallRaw sends a request with raw params and waits for a response.
func (c *Conn) CallRaw(ctx context.Context, method string, params json.RawMessage) (*RPCMessage, error) {
	return c.callRaw(ctx, method, params, nil)
}

// callRaw closes an internal observer at the exact matched read boundary.
func (c *Conn) callRaw(ctx context.Context, method string, params json.RawMessage, onResponse func()) (*RPCMessage, error) {
	return c.callWithStop(ctx, method, params, onResponse, nil)
}

// callWithStop serializes one optional prompt stop after the request write.
// The worker remains occupied until settlement, even after forwarding Stop.
func (c *Conn) callWithStop(ctx context.Context, method string, params json.RawMessage, onResponse func(), stop <-chan json.RawMessage) (*RPCMessage, error) {
	id := atomic.AddInt64(&c.nextID, 1)
	idRaw := json.RawMessage(fmt.Sprintf("%d", id))

	msg := &RPCMessage{
		JSONRPC: JSONRPCVersion,
		ID:      idRaw,
		Method:  method,
		Params:  params,
	}

	respCh := make(chan *RPCMessage, 1)
	key := string(idRaw)
	c.pendingMu.Lock()
	select {
	case <-c.lifetime.Done():
		c.pendingMu.Unlock()
		return nil, c.connectionClosedErr()
	default:
	}
	c.pending[key] = respCh
	if onResponse != nil {
		c.responseObservers[key] = onResponse
	}
	c.pendingMu.Unlock()
	defer func() {
		c.pendingMu.Lock()
		delete(c.pending, key)
		delete(c.responseObservers, key)
		c.pendingMu.Unlock()
	}()
	if err := c.SendMessage(msg); err != nil {
		return nil, err
	}
	for {
		// Prioritize an already-received response over forwarding a late cancel.
		select {
		case resp, ok := <-respCh:
			if !ok {
				return nil, c.connectionClosedErr()
			}
			return resp, nil
		default:
		}
		select {
		case <-ctx.Done():
			return nil, ctx.Err()
		case raw := <-stop:
			if err := c.NotifyRaw("session/cancel", raw); err != nil {
				if errors.Is(err, ErrConnectionClosed) {
					return nil, err
				}
			}
			stop = nil
		case resp, ok := <-respCh:
			if !ok {
				return nil, c.connectionClosedErr()
			}
			return resp, nil
		}
	}
}

// Notify sends a JSON-RPC notification.
func (c *Conn) Notify(method string, params interface{}) error {
	var rawParams json.RawMessage
	if params != nil {
		data, err := json.Marshal(params)
		if err != nil {
			return fmt.Errorf("marshal params: %w", err)
		}
		rawParams = data
	}
	return c.NotifyRaw(method, rawParams)
}

// NotifyRaw sends a JSON-RPC notification with raw params.
func (c *Conn) NotifyRaw(method string, params json.RawMessage) error {
	msg := &RPCMessage{
		JSONRPC: JSONRPCVersion,
		Method:  method,
		Params:  params,
	}
	return c.SendMessage(msg)
}

// SendResponse sends a JSON-RPC response.
func (c *Conn) SendResponse(resp *RPCResponse) error {
	if resp.JSONRPC == "" {
		resp.JSONRPC = JSONRPCVersion
	}
	return c.send(resp)
}

// SendMessage sends a raw JSON-RPC message.
func (c *Conn) SendMessage(msg *RPCMessage) error {
	if msg.JSONRPC == "" {
		msg.JSONRPC = JSONRPCVersion
	}
	return c.send(msg)
}

func (c *Conn) send(msg interface{}) error {
	data, err := json.Marshal(msg)
	if err != nil {
		return fmt.Errorf("marshal message: %w", err)
	}

	// Local rejections leave the stream intact. A failed write may have
	// emitted a partial frame, so no caller can safely reuse the transport.
	if err := validateLineMessage(data); err != nil {
		return err
	}
	c.writeMu.Lock()
	defer c.writeMu.Unlock()
	if c.lifetime.Err() != nil {
		return c.connectionClosedErr()
	}
	if err := writeValidatedLine(c.writer, data); err != nil {
		c.markClosed(err)
		return c.connectionClosedErr()
	}
	return nil
}

func (c *Conn) handleRequest(msg *RPCMessage) (*RPCResponse, error) {
	c.handlerMu.RLock()
	handler := c.handler
	c.handlerMu.RUnlock()
	if handler == nil {
		return NewErrorResponse(msg.ID, ErrMethodNotFound, "method not found"), nil
	}
	return handler(msg)
}

func (c *Conn) deliverResponse(msg *RPCMessage) {
	key := string(msg.ID)
	c.pendingMu.Lock()
	ch, ok := c.pending[key]
	var observer func()
	if ok {
		delete(c.pending, key)
		observer = c.responseObservers[key]
		delete(c.responseObservers, key)
	}
	c.pendingMu.Unlock()
	if ok {
		if observer != nil {
			observer()
		}
		ch <- msg
	}
}

func (c *Conn) markClosed(err error) {
	if err == nil {
		err = io.EOF
	}
	c.closeOnce.Do(func() {
		c.closeErr.Store(err)
		c.pendingMu.Lock()
		c.closeLifetime()
		pending := c.pending
		c.pending = make(map[string]chan *RPCMessage)
		c.responseObservers = make(map[string]func())
		c.pendingMu.Unlock()
		for _, ch := range pending {
			close(ch)
		}
		// Unblock a read waiting on the next frame after a worker write fails.
		if c.input != nil {
			_ = c.input.Close()
		}
		// Duplex transports usually share a pointer. Value wrappers may
		// contain slices, so only compare endpoints when safe.
		if output, ok := c.writer.(io.Closer); ok && (!reflect.ValueOf(output).Comparable() || output != c.input) {
			_ = output.Close()
		}
	})
}

func (c *Conn) connectionClosedErr() error {
	value := c.closeErr.Load()
	if value == nil {
		return ErrConnectionClosed
	}
	inner, ok := value.(error)
	if !ok || inner == nil {
		return ErrConnectionClosed
	}
	if errors.Is(inner, ErrConnectionClosed) {
		return inner
	}
	return fmt.Errorf("%w: %w", ErrConnectionClosed, inner)
}
