(function ( w, d ) {
	'use strict';

	var _v = '0.9',
		_id = -1;

	function PKAE () {
		var q = this; // keeping track of current context

		q.el = null; // reference of main html element
		q.id = ++_id; // auto incremental id
		q._deps = {}; // dependencies

		w.PKAudioList[q.id] = q;

		var events = {};

		q.fireEvent = function ( eventName, value, value2 ) {
			if (q.multitrack &&
				typeof eventName === 'string' &&
				eventName.substr (0, 7) === 'Request' &&
				q.multitrack.Propagate &&
				q.multitrack.Propagate ( eventName, value, value2 ))
			{
				return (true);
			}

			var group = events[eventName];
			if (!group) return (false);

			var l = group.length;
			while (l-- > 0) {
				group[l] && group[l] ( value, value2 );
			}
		};

		q.listenFor = function ( eventName, callback ) {
			if (!events[eventName])
				events[eventName] = [ callback ];
			else
				events[eventName].unshift ( callback  );
		};

		q.stopListeningFor = function ( eventName, callback ) {
			var group = events[eventName];
			if (!group) return (false);

			var l = group.length;
			while (l-- > 0) {
				if (group[l] && group[l] === callback) {
					group[l] = null; break;
				}
			}
		};

		q.stopListeningForName = function ( eventName ) {
			var group = events[eventName];
			if (!group) return (false);
			events[eventName] = null;
		};

		q.wheelInfo = function ( e ) {
			var m = e.deltaMode === 1 ? 16 : (e.deltaMode === 2 ? w.innerHeight : 1);
			var x = (e.deltaX || 0) * m;
			var y = (e.deltaY || 0) * m;
			if (e.shiftKey && Math.abs (x) < Math.abs (y)) {
				x = y;
				y = 0;
			}
			return {
				x: x,
				y: y,
				ax: Math.abs (x),
				ay: Math.abs (y),
				pinch: !!e.ctrlKey
			};
		};

		q.wheelZoomFactor = function ( delta ) {
			return Math.max (0.2, Math.min (5, Math.pow (1.0025, -delta)));
		};

		q.fadeGain = function ( p ) {
			p = p < 0 ? 0 : (p > 1 ? 1 : p);
			return p * p;
		};

		q.init = function ( el_id, ui ) {
			q.el = d.getElementById ( el_id );
			q.ui = ui;
			q.state = new q._deps.state ( 96, q );
			q.multitrack = new q._deps.multitrack ( q );
			q.multitrack.Toggle ( true );
			return q;
		};

		// check if we are mobile and hide tooltips on hover
		q.isMobile = (/iphone|ipod|ipad|android/).test
			(navigator.userAgent.toLowerCase ());
	};

	!w.PKAudioList && (w.PKAudioList = []);

	// ideally we do not want a global singleto refferencing our audio tool
	// but since this is a limited demo we can safely do it.
	w.PKAudioEditor = new PKAE ();

	PKAudioList.push (w.PKAudioEditor); // keeping track in the audiolist array of our instance

})( window, document );
