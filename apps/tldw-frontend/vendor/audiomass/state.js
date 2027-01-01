(function ( PKAE ) {
	'use strict';

	function PKState ( _depth, app ) {
		if (!_depth) _depth = 1;

		var q = this;

		var _id = 1;

		q.canUndo = function () { return undo_state_list.length > 0; };
		q.canRedo = function () { return redo_state_list.length > 0; };
		var _fireEvent = app.fireEvent;
		var _listenFor = app.listenFor;

		var undo_state_list = [];
		var redo_state_list = [];

		q.trimAudioHistory = function (live, max_extra, originalFor) {
			if (max_extra === undefined) max_extra = 128 * 1024 * 1024;
			var seen = new Set (live);
			var bytes = 0;
			var did_trim = false;

			function include (state) {
				if (!state.mt) return true;
				var additional = new Set ();
				var size = 0;
				for (var clip of state.mt.clips) {
					var original = originalFor && originalFor (clip.buffer);
					for (var buffer of [clip.buffer, original]) {
						if (!buffer || seen.has (buffer) || additional.has (buffer)) continue;
						additional.add (buffer);
						size += buffer.length * buffer.numberOfChannels * Float32Array.BYTES_PER_ELEMENT;
					}
				}
				if (bytes + size > max_extra) return false;
				bytes += size;
				for (var buffer of additional) seen.add (buffer);
				return true;
			}

			// Keep the contiguous history nearest to the current edit.
			for (var i = undo_state_list.length - 1; i >= 0; --i) {
				if (!include (undo_state_list[i])) {
					undo_state_list.splice (0, i + 1);
					did_trim = true;
					break;
				}
			}
			for (var j = 0; j < redo_state_list.length; ++j) {
				if (!include (redo_state_list[j])) {
					redo_state_list.splice (j);
					did_trim = true;
					break;
				}
			}
			if (did_trim) _fireEvent ('DidStateChange', undo_state_list, redo_state_list);
			return seen;
		};

		function liveEditorBuffer () {
			var eng = app.engine;
			return eng && eng.wavesurfer && eng.wavesurfer.backend ?
				eng.wavesurfer.backend.buffer : null;
		}

		function currentStateFor ( state ) {
			var current = {
				data: liveEditorBuffer ()
			};
			if (state.type === 'mult' && app.multitrack)
				current.mt = app.multitrack.getState ();
			if (state.type === 'mrk' && app.mrk)
				current.markers = app.mrk.ser (state.ctx);
			return current;
		}

		function updateStateData ( state, current ) {
			state.data = current.data;
			if (current.mt) state.mt = current.mt;
			if (current.markers) state.markers = current.markers;
		}

		q.getLastUndoState = function () {
			return (undo_state_list [ undo_state_list.length - 1]);
		};

		q.pushUndoState = function ( state ) {
			if (!state) return (false);

			if (!state.id) state.id = ++_id;
			if (undo_state_list.length >= _depth) undo_state_list.shift ();

			if (undo_state_list.length > 0)
			{
				if (undo_state_list[undo_state_list.length - 1].id !== state.id - 1)
					undo_state_list = [];
			}
			if (redo_state_list.length > 0)
			{
				if (redo_state_list[0].id !== state.id + 1)
					redo_state_list = [];
			}

			undo_state_list.push ( state );

			_fireEvent ( 'StatePush', undo_state_list.length );
			_fireEvent ( 'DidStateChange', undo_state_list, redo_state_list);

			return (true);
		};

		q.popUndoState = function () {
			var last_state =undo_state_list.pop ();

			if (last_state) {
				var current = currentStateFor ( last_state );

				_fireEvent ( 'StateDidPop', last_state, 1 );

				// a listener that could not apply the snapshot flags it -
				// put the entry back untouched so history is not corrupted
				if (last_state._restore_failed) {
					delete last_state._restore_failed;
					undo_state_list.push ( last_state );
					_fireEvent ( 'DidStateChange', undo_state_list, redo_state_list);
					return ( null );
				}

				if (redo_state_list.length > 0)
				{
					if (redo_state_list[0].id !== last_state.id + 1)
						redo_state_list = [];
				}

				updateStateData ( last_state, current );
				redo_state_list.unshift (last_state);
				_fireEvent ('DidEditMultitrack');

				_fireEvent ( 'DidStateChange', undo_state_list, redo_state_list);
			}

			return (last_state);
		};

		q.shiftRedoState = function () {
			var last_state = redo_state_list.shift ();

			if (last_state) {
				var current = currentStateFor ( last_state );

				_fireEvent ( 'StateDidPop', last_state, 0 );

				// see popUndoState - a failed restore must be a no-op
				if (last_state._restore_failed) {
					delete last_state._restore_failed;
					redo_state_list.unshift ( last_state );
					_fireEvent ( 'DidStateChange', undo_state_list, redo_state_list);
					return ( null );
				}

				if (undo_state_list.length > 0)
				{
					if (undo_state_list[undo_state_list.length - 1].id !== last_state.id - 1)
						undo_state_list = [];
				}

				updateStateData ( last_state, current );
				undo_state_list.push (last_state);
				_fireEvent ('DidEditMultitrack');

				_fireEvent ( 'DidStateChange', undo_state_list, redo_state_list);
			}

			return (last_state);
		};

		q.clearAllState = function () {
			undo_state_list = [];
			redo_state_list = [];

			_fireEvent ( 'StateClearAll' );
			_fireEvent ( 'DidStateChange', [], []);
		};

		_listenFor ('StateRequestPush', function ( _state ) {
			q.pushUndoState ( _state );
		});
		_listenFor ('StateRequestUndo', function () {
			q.popUndoState ();
		});
		_listenFor ('StateRequestRedo', function () {
			q.shiftRedoState ();
		});
		_listenFor ('StateRequestClearAll', function () {
			q.clearAllState ();
		});
		_listenFor ('StateRequestLastState', function () {
			_fireEvent ('StateDidLastState', q.getLastUndoState ());
		});
		// -
	};

	PKAE._deps.state = PKState;

})( PKAudioEditor );
