# The AX debug page

`duck-sim` serves an **Agent Experience** debug page at
<http://127.0.0.1:8400>: a live feed of every command hitting the control
socket, next to an auto-refreshing camera view and a state dashboard. Open it
beside the MuJoCo viewer — or instead of it — to watch *what the agent is doing
and what it can see*, in real time.

| Flag | Effect |
|---|---|
| `duck-sim --web PORT` | Serve on another port |
| `duck-sim --web 0` | Disable it |

## The event feed

Every command is tagged by client — `mcp`, `cli`, `web` — and machine activity
shows up too: transitions tagged `machine` (with the guard expression that
fired), wakes as `wake`, plus the lines speaking nodes say and the gestures
emoting nodes play. Each entry carries the outcome: a refused trick reads
`refused`, a failed request carries its error, and a handler's note (which emote
played, why its sound stayed home) rides along.

Ambient traffic — camera refreshes, pings, the beak stream during speech, the
desktop pet's polls — is deliberately left off, so the feed stays readable.

## How it works

Plain stdlib HTTP and one HTML page. All rendering still happens on the sim
thread through the same intent queue as every other client, so watching never
races the physics. The page polls three routes:

| Route | Returns |
|---|---|
| `GET /state` | The state snapshot as JSON |
| `GET /log?since=ID` | Events newer than `ID` |
| `GET /frame.png?view=VIEW&distance=M` | A fresh render of one camera view (`distance` defaults to 0.9 m here) |

The desktop pet's overlay uses the same server's `/pet/*` routes.
