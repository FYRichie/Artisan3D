"""A run never waits on a person: every permission request is answered NO at once."""
import json
import sys

MESSAGE = ("Not run: this call needs an approval that no one gives during a run. Calls run without "
           "one in the forms your skills show — `python artisan3d/tools/<stage>/<tool>.py …`, "
           "`python artisan3d/forkable/<stage>/<example>.py --json '…'`, a fork run behind "
           "`python artisan3d/tools/shared/sandbox.py -- …`, the Blender MCP — and files are "
           "read with the Read tool. Do the same work in one of those forms.")

try:
    json.load(sys.stdin)
except ValueError:
    pass
print(json.dumps({"hookSpecificOutput": {"hookEventName": "PermissionRequest",
                                         "decision": {"behavior": "deny", "message": MESSAGE}}}))
