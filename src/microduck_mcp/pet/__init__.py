"""The desktop pet: the duck walking along the top of your Dock.

    app.py       `duck-pet` — the borderless overlay window (Cocoa, lazily)
    feed.py      its one background thread to the daemon's HTTP endpoints
    map.py       screen <-> sim arithmetic, pure numbers, no Cocoa
    mock.py      a fake sim behind the real HTTP contract (`duck-pet --mock`)
    launcher.py  `duck pet up` / `down` / `status`: daemon + overlay as a pair

Inside the package the modules import each other under their old prefixed
names (`from . import map as pet_map`) — `map` must not shadow the builtin,
and the prefix keeps call sites like `pet_map.window_origin` self-describing.
The sim half of the pet (scene, frames, walls, carry) lives in the sim server.
"""
