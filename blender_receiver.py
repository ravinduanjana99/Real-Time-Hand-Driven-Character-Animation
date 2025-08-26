import bpy, json, socket, threading, queue
from mathutils import Vector, Quaternion

# Settings
PORT = 5006
ARMATURE_NAME = "Skelet"
APPLY_STRENGTH = 0.5
DEBUG = True

# Bones to control
BONE_CANDIDATES = {
    "L_UPPERARM": ["UpArm.L"], "R_UPPERARM": ["UpArm.R"],
    "L_FOREARM": ["LowArm.L"], "R_FOREARM": ["LowArm.R"],
    "L_PALM": ["Palm.L"], "R_PALM": ["Palm.R"],
    "HIP": ["Hip"], "SPINE": ["Spine"], "HEAD": ["Head"]
}

# Globals
data_q = queue.Queue(maxsize=1)
stop_flag = False
_resolved_bones = {}
_rest_dirs = {}
_prev_quats = {}
_udp_thread = None
_timer_owner = None

# Utils 
def quat_between(v_from: Vector, v_to: Vector) -> Quaternion:
    vf, vt = v_from.normalized(), v_to.normalized()
    dot = max(min(vf.dot(vt),1.0), -1.0)
    if dot > 0.9999: return Quaternion()
    if dot < -0.9999:
        axis = vf.orthogonal().normalized()
        return Quaternion(axis, 3.14159)
    axis = vf.cross(vt)
    angle = vf.angle(vt)
    return Quaternion(axis, angle)

def get_armature_obj():
    obj = bpy.data.objects.get(ARMATURE_NAME)
    if obj and obj.type == 'ARMATURE': return obj
    for ob in bpy.context.scene.objects:
        if ob.type == 'ARMATURE': return ob
    return None

def resolve_bones(arm):
    _resolved_bones.clear()
    for key, candidates in BONE_CANDIDATES.items():
        for name in candidates:
            pb = arm.pose.bones.get(name)
            if pb:
                _resolved_bones[key] = pb
                if DEBUG: print(f"Resolved {key} -> {name}")
                break
    print("[PoseReceiver] Bones resolved")

def capture_rest_dirs():
    _rest_dirs.clear()
    for key, pb in _resolved_bones.items():
        rest = pb.bone.tail_local - pb.bone.head_local
        if rest.length < 1e-8: rest = Vector((0,1,0))
        _rest_dirs[key] = rest.normalized()

def apply_vectors_to_bones(vectors):
    for key, pb in _resolved_bones.items():
        v = vectors.get(key)
        if not v: continue
        try:
            v_local = Vector([v[0], -v[2], v[1]])
            rest = _rest_dirs.get(key, Vector((0,1,0)))
            q_delta = quat_between(rest, v_local)

            pb.rotation_mode = 'QUATERNION'
            current = pb.rotation_quaternion.copy()
            prev_q = _prev_quats.get(key, current)

            # Chain rotations: upper->forearm->palm, spine->head
            if "FOREARM" in key:
                upper_q = _prev_quats.get(key.replace("FOREARM","UPPERARM"))
                if upper_q: q_delta = upper_q @ q_delta
            if "PALM" in key:
                fore_q = _prev_quats.get(key.replace("PALM","FOREARM"))
                if fore_q: q_delta = fore_q @ q_delta
            if key == "HEAD":
                spine_q = _prev_quats.get("SPINE")
                if spine_q: q_delta = spine_q @ q_delta

            pb.rotation_quaternion = prev_q.slerp(q_delta, APPLY_STRENGTH)
            _prev_quats[key] = pb.rotation_quaternion
        except Exception as e:
            print(f"[PoseReceiver] Error applying {key}: {e}")

# UDP Listener
def udp_listener():
    global stop_flag
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", PORT))
    sock.settimeout(0.25)
    print(f"[PoseReceiver] Listening on 127.0.0.1:{PORT}")
    while not stop_flag:
        try:
            packet, _ = sock.recvfrom(65535)
            msg = json.loads(packet.decode("utf-8"))
            if not data_q.empty():
                try: data_q.get_nowait()
                except: pass
            data_q.put_nowait(msg)
        except: continue
    sock.close()
    print("[PoseReceiver] UDP stopped")

# Blender Modal Operator
class POSE_OT_stream_driver(bpy.types.Operator):
    bl_idname = "pose.stream_driver"
    bl_label = "Pose Stream Driver (Start)"
    _timer = None

    def modal(self, context, event):
        if event.type == 'TIMER':
            if data_q.empty(): return {'PASS_THROUGH'}
            try: msg = data_q.get_nowait()
            except: return {'PASS_THROUGH'}
            vectors = msg.get("vectors", {})
            if vectors: apply_vectors_to_bones(vectors)
            for area in context.screen.areas:
                if area.type == 'VIEW_3D': area.tag_redraw()
        return {'PASS_THROUGH'}

    def execute(self, context):
        global _udp_thread, stop_flag, _timer_owner
        arm = get_armature_obj()
        if not arm:
            self.report({'ERROR'}, "No armature found")
            return {'CANCELLED'}
        bpy.context.view_layer.objects.active = arm
        bpy.ops.object.mode_set(mode='POSE')
        resolve_bones(arm)
        capture_rest_dirs()
        if _udp_thread is None or not _udp_thread.is_alive():
            stop_flag = False
            th = threading.Thread(target=udp_listener, daemon=True)
            th.start()
            _udp_thread = th
        wm = context.window_manager
        self._timer = wm.event_timer_add(1/60, window=context.window)
        _timer_owner = self._timer
        wm.modal_handler_add(self)
        print("[PoseReceiver] Stream started")
        return {'RUNNING_MODAL'}

    def cancel(self, context):
        global stop_flag
        stop_flag = True
        wm = context.window_manager
        if self._timer: wm.event_timer_remove(self._timer)

class POSE_OT_stream_stop(bpy.types.Operator):
    bl_idname = "pose.stream_stop"
    bl_label = "Pose Stream Driver (Stop)"
    def execute(self, context):
        global stop_flag, _timer_owner
        stop_flag = True
        wm = context.window_manager
        if _timer_owner:
            try: wm.event_timer_remove(_timer_owner)
            except: pass
            _timer_owner = None
        print("[PoseReceiver] Stop requested")
        return {'FINISHED'}

# Register
classes = (POSE_OT_stream_driver, POSE_OT_stream_stop)
def register():
    for c in classes: bpy.utils.register_class(c)
def unregister():
    for c in reversed(classes): bpy.utils.unregister_class(c)

if __name__ == "__main__":
    try: unregister()
    except: pass
    register()
    try: bpy.ops.pose.stream_driver('INVOKE_DEFAULT')
    except: print("Use F3 → Pose Stream Driver (Start)")
