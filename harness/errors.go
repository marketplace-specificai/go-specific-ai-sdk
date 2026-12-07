package harness

import "errors"

var (
	// ErrConfig: the harness cannot be set up (unknown task, no contract, a
	// contract tool without an implementation, ...).
	ErrConfig = errors.New("harness configuration")
	// ErrModel: the model endpoint failed.
	ErrModel = errors.New("harness model")
)
