bl_info = {
    'name': 'Blender Snap Together',
    'author': 'Creative Editor: Hai Dang Phung Ba',
    'version': (1, 2, 0),
    'blender': (3, 5, 0),
    'location': '3D View > Sidebar > Blender Snap',
    'description': 'Pick a face on a source object, then a face on a target object to align and snap them together.',
    'category': 'Object',
}

import bpy
import gpu
import blf
from gpu_extras.batch import batch_for_shader
from bpy.props import FloatProperty, BoolProperty, IntProperty
from mathutils import Vector, Matrix
from bpy_extras import view3d_utils


def arrow_length_from_level(level):
    """Convert the ten discrete UI steps into a useful world-space length."""
    level = max(1, min(10, int(level)))
    return 0.25 + (level - 1) * (4.75 / 9.0)


def raycast_face(context, event):
    region = context.region
    rv3d = context.region_data
    if region is None or rv3d is None:
        return None
    coord = (event.mouse_region_x, event.mouse_region_y)
    ray_origin = view3d_utils.region_2d_to_origin_3d(region, rv3d, coord)
    ray_dir = view3d_utils.region_2d_to_vector_3d(region, rv3d, coord).normalized()
    depsgraph = context.evaluated_depsgraph_get()
    best = None
    # Test visible mesh objects. The closest hit wins, independent of selection state.
    for obj in context.visible_objects:
        if obj.type != 'MESH' or obj.hide_get() or obj.hide_viewport:
            continue
        eval_obj = obj.evaluated_get(depsgraph)
        try:
            inv = eval_obj.matrix_world.inverted()
            o_local = inv @ ray_origin
            d_local = (inv.to_3x3() @ ray_dir).normalized()
            hit, loc, normal, poly_index = eval_obj.ray_cast(o_local, d_local)
        except (ValueError, RuntimeError):
            continue
        if not hit or poly_index < 0:
            continue
        world_loc = eval_obj.matrix_world @ loc
        distance = (world_loc - ray_origin).length
        if best is None or distance < best['distance']:
            mesh = eval_obj.data
            if poly_index >= len(mesh.polygons):
                continue
            poly = mesh.polygons[poly_index]
            world_center = eval_obj.matrix_world @ poly.center
            world_normal = (eval_obj.matrix_world.to_3x3() @ poly.normal).normalized()
            best = {
                'object': obj,
                'eval_object': eval_obj,
                'poly_index': poly_index,
                'center': world_center,
                'normal': world_normal,
                'hit': world_loc,
                'distance': distance,
            }
    return best


def _face_world_vertices(pick):
    """Return the picked polygon's world-space vertices."""
    mesh = pick['eval_object'].data
    poly = mesh.polygons[pick['poly_index']]
    matrix = pick['eval_object'].matrix_world
    return [matrix @ mesh.vertices[i].co for i in poly.vertices]


def pick_face_edge(context, event, pick):
    """Pick the polygon edge nearest to the mouse, without requiring a second raycast.

    This is intentionally limited to the already selected face. It lets users pick an
    edge even when the other object is closer to the viewport ray at that pixel.
    """
    if not pick or context.region is None or context.region_data is None:
        return None
    verts = _face_world_vertices(pick)
    if len(verts) < 2:
        return None
    mouse = Vector((event.mouse_region_x, event.mouse_region_y))
    best = None
    for i, a in enumerate(verts):
        b = verts[(i + 1) % len(verts)]
        pa = view3d_utils.location_3d_to_region_2d(context.region, context.region_data, a)
        pb = view3d_utils.location_3d_to_region_2d(context.region, context.region_data, b)
        if pa is None or pb is None:
            continue
        ab = pb - pa
        denom = ab.length_squared
        t = 0.0 if denom < 1e-8 else max(0.0, min(1.0, (mouse - pa).dot(ab) / denom))
        closest = pa + ab * t
        distance = (mouse - closest).length
        if best is None or distance < best['screen_distance']:
            direction = (b - a)
            if direction.length < 1e-8:
                continue
            best = {
                'index': i,
                'start': a,
                'end': b,
                'direction': direction.normalized(),
                'screen_distance': distance,
            }
    # Avoid accepting an accidental click far away from the selected polygon.
    return best if best and best['screen_distance'] <= 32.0 else None


def _edge_aligned_rotation(source_pick, target_pick, source_edge, target_edge):
    """Build a world-space rotation matching face normals and selected edge axes."""
    source_normal = source_pick['normal'].normalized()
    target_normal = target_pick['normal'].normalized()
    # Faces meet back-to-back. The source normal therefore points opposite target normal.
    desired_source_normal = -target_normal
    source_axis = source_edge['direction'].normalized()
    target_axis = target_edge['direction'].normalized()
    # Remove any numerical component along the face normal and normalize in-plane axes.
    source_axis = (source_axis - source_normal * source_axis.dot(source_normal)).normalized()
    target_axis = (target_axis - desired_source_normal * target_axis.dot(desired_source_normal)).normalized()
    # Pick the sign that gives the shortest twist while still making the edges parallel.
    if source_axis.dot(target_axis) < 0.0:
        target_axis.negate()
    source_side = source_normal.cross(source_axis).normalized()
    target_side = desired_source_normal.cross(target_axis).normalized()
    source_frame = Matrix((source_axis, source_side, source_normal)).transposed()
    target_frame = Matrix((target_axis, target_side, desired_source_normal)).transposed()
    return target_frame @ source_frame.inverted()


def align_source_to_target(source_pick, target_pick, offset, keep_rotation=False,
                           source_edge=None, target_edge=None):
    source = source_pick['object']
    target_center = target_pick['center']
    target_normal = target_pick['normal'].normalized()
    source_center = source_pick['center']
    source_normal = source_pick['normal'].normalized()

    # The two selected faces become coplanar and face one another.
    # Optional offset moves the source away from the target along target normal.
    if keep_rotation:
        rotation_3x3 = Matrix.Identity(3)
    elif source_edge and target_edge:
        rotation_3x3 = _edge_aligned_rotation(source_pick, target_pick, source_edge, target_edge)
    else:
        rotation_3x3 = source_normal.rotation_difference(-target_normal).to_matrix()

    old_world = source.matrix_world.copy()
    rotation_world = rotation_3x3.to_4x4()
    desired_center = target_center + target_normal * offset
    # Rotate around the selected source face center, then place it on the target face.
    new_world = (Matrix.Translation(desired_center) @
                 rotation_world @
                 Matrix.Translation(-source_center) @ old_world)
    source.matrix_world = new_world



def draw_arrow(start, direction, length, color):
    direction = direction.normalized()
    end = start + direction * length
    # Pick a stable perpendicular basis for the arrow head.
    side = direction.cross(Vector((0, 0, 1)))
    if side.length < 1e-4:
        side = direction.cross(Vector((0, 1, 0)))
    side.normalize()
    other = direction.cross(side).normalized()
    head_len = min(length * 0.28, 0.18)
    head_width = head_len * 0.55
    points = [start, end,
              end, end - direction * head_len + side * head_width,
              end, end - direction * head_len - side * head_width,
              end, end - direction * head_len + other * head_width,
              end, end - direction * head_len - other * head_width]
    shader = gpu.shader.from_builtin('3D_UNIFORM_COLOR')
    batch = batch_for_shader(shader, 'LINES', {'pos': points})
    shader.bind()
    shader.uniform_float('color', color)
    batch.draw(shader)



def create_curve_arrow(name, pick, length, color, reverse=False):
    direction = pick['normal'].normalized()
    if reverse:
        direction.negate()
        end = pick['center']
        start = end - direction * length
    else:
        start = pick['center']
        end = start + direction * length
    side = direction.cross(Vector((0, 0, 1)))
    if side.length < 1e-4:
        side = direction.cross(Vector((0, 1, 0)))
    side.normalize()
    other = direction.cross(side).normalized()
    head_len = min(length * 0.28, 0.18)
    head_width = head_len * 0.55
    segments = [
        (start, end),
        (end, end - direction * head_len + side * head_width),
        (end, end - direction * head_len - side * head_width),
        (end, end - direction * head_len + other * head_width),
        (end, end - direction * head_len - other * head_width),
    ]
    curve = bpy.data.curves.new(name + '_Curve', type='CURVE')
    curve.dimensions = '3D'
    curve.resolution_u = 1
    curve.bevel_depth = max(length * 0.018, 0.006)
    curve.resolution_u = 1
    for a, b in segments:
        spline = curve.splines.new('POLY')
        spline.points.add(1)
        spline.points[0].co = (*a, 1.0)
        spline.points[1].co = (*b, 1.0)
    obj = bpy.data.objects.new(name, curve)
    obj.color = (*color, 1.0)
    obj.show_in_front = True
    obj.hide_select = True
    obj.hide_render = True
    obj['maya_snap_preview'] = True
    bpy.context.collection.objects.link(obj)
    return obj


def refresh_curve_arrows(op):
    for obj in op._arrow_objects:
        if obj and obj.name in bpy.data.objects:
            bpy.data.objects.remove(obj, do_unlink=True)
    op._arrow_objects.clear()
    if op._source:
        op._arrow_objects.append(create_curve_arrow(
            'MayaSnap_SourceArrow', op._source, op._arrow_length, (0.05, 0.65, 1.0)))
    pick = op._target or op._hover
    if pick and (not op._source or pick['object'] != op._source['object']):
        op._arrow_objects.append(create_curve_arrow(
            'MayaSnap_TargetArrow', pick, op._arrow_length, (1.0, 0.3, 0.02), reverse=True))


def draw_snap_preview(op):
    """Pixel-width selected-edge overlay, independent of mesh shading and line drivers."""
    context = bpy.context
    if context.area != op._area or context.region_data is None:
        return
    edges = ((op._source_edge, (1.0, 1.0, 1.0, 1.0)),
             (op._target_edge, (1.0, 0.45, 0.03, 1.0)))
    if not any(edge for edge, color in edges):
        return
    if op._edge_shader is None:
        name = 'UNIFORM_COLOR' if bpy.app.version >= (4, 0, 0) else '3D_UNIFORM_COLOR'
        op._edge_shader = gpu.shader.from_builtin(name)
    shader = op._edge_shader
    old_depth = gpu.state.depth_test_get()
    old_blend = gpu.state.blend_get()
    try:
        gpu.state.depth_test_set('NONE')
        gpu.state.blend_set('ALPHA')
        for edge, color in edges:
            if edge is None:
                continue
            a = view3d_utils.location_3d_to_region_2d(context.region, context.region_data, edge['start'])
            b = view3d_utils.location_3d_to_region_2d(context.region, context.region_data, edge['end'])
            if a is None or b is None or (b - a).length < 0.01:
                continue
            delta = (b - a).normalized()
            side = Vector((-delta.y, delta.x))
            # Triangles guarantee consistent pixel width across graphics backends.
            for width, rgba in ((5.0, (0.02, 0.02, 0.02, 0.8)), (2.5, color)):
                d = side * width * 0.5
                corners = (a+d, a-d, b-d, b+d)
                positions = [(v.x, v.y, 0.0) for v in corners]
                batch = batch_for_shader(shader, 'TRIS', {'pos': positions},
                                         indices=((0, 1, 2), (0, 2, 3)))
                shader.bind()
                shader.uniform_float('color', rgba)
                batch.draw(shader)
    finally:
        gpu.state.blend_set(old_blend)
        gpu.state.depth_test_set(old_depth)


def set_overlay_font_size(font_id, size):
    if bpy.app.version < (4, 0, 0):
        blf.size(font_id, size, 72)
    else:
        blf.size(font_id, size)


def draw_snap_overlay(op):
    # POST_PIXEL callback: always-visible state indicator and instructions.
    if bpy.context.area != op._area:
        return
    font_id = 0
    set_overlay_font_size(font_id, 20)
    blf.position(font_id, 24, 50, 0)
    blf.color(font_id, 0.15, 0.85, 1.0, 1.0)
    blf.draw(font_id, 'BLENDER SNAP ACTIVE')
    set_overlay_font_size(font_id, 14)
    blf.position(font_id, 24, 28, 0)
    blf.color(font_id, 1.0, 1.0, 1.0, 1.0)
    if op._source is None:
        text = 'Click SOURCE face  |  Esc cancels'
    elif op._target is None:
        text = 'Click TARGET face  |  Enter commits  |  Esc cancels'
    elif op._source_edge is None:
        text = 'Click SOURCE edge (optional)  |  Enter = face-only'
    elif op._target_edge is None:
        text = 'Click TARGET edge  |  Enter = face-only'
    else:
        text = 'EDGES READY  |  Press Enter to snap  |  Esc cancels'
    blf.draw(font_id, text)


class VIEW3D_OT_maya_snap_together(bpy.types.Operator):
    bl_idname = 'view3d.maya_snap_together'
    bl_label = 'Blender Snap Together'
    bl_description = 'Click a source face, click a target face, then press Enter to commit'
    bl_options = {'REGISTER', 'UNDO'}

    _source = None
    _target = None
    _source_edge = None
    _target_edge = None
    _hover = None
    _area = None
    _draw_handle = None
    _draw_pixel_handle = None
    _arrow_objects = []
    _arrow_length = 0.5

    def invoke(self, context, event):
        if context.area.type != 'VIEW_3D':
            self.report({'ERROR'}, 'Run this tool from a 3D Viewport')
            return {'CANCELLED'}
        self._source = None
        self._target = None
        self._source_edge = None
        self._target_edge = None
        self._hover = None
        self._area = context.area
        self._arrow_length = arrow_length_from_level(context.scene.maya_snap_settings.arrow_size)
        self._hover = raycast_face(context, event)
        self._draw_handle = None
        self._edge_shader = None
        self._arrow_objects = []
        refresh_curve_arrows(self)
        self._draw_handle = bpy.types.SpaceView3D.draw_handler_add(
            draw_snap_preview, (self,), 'WINDOW', 'POST_PIXEL')
        self._draw_pixel_handle = bpy.types.SpaceView3D.draw_handler_add(
            draw_snap_overlay, (self,), 'WINDOW', 'POST_PIXEL')
        context.window_manager.modal_handler_add(self)
        context.workspace.status_text_set('Blender Snap: click SOURCE face, click TARGET face, press Enter to commit (Esc cancels)')
        context.area.tag_redraw()
        return {'RUNNING_MODAL'}

    def _finish(self, context, cancelled=False):
        if self._draw_handle is not None:
            bpy.types.SpaceView3D.draw_handler_remove(self._draw_handle, 'WINDOW')
            self._draw_handle = None
        if self._draw_pixel_handle is not None:
            bpy.types.SpaceView3D.draw_handler_remove(self._draw_pixel_handle, 'WINDOW')
            self._draw_pixel_handle = None
        for obj in self._arrow_objects:
            if obj and obj.name in bpy.data.objects:
                bpy.data.objects.remove(obj, do_unlink=True)
        self._arrow_objects.clear()
        context.workspace.status_text_set(None)
        context.area.tag_redraw()
        return {'CANCELLED' if cancelled else 'FINISHED'}

    def modal(self, context, event):
        if context.area != self._area:
            return {'PASS_THROUGH'}
        if event.type in {'ESC', 'RIGHTMOUSE'}:
            return self._finish(context, cancelled=True)
        if event.type == 'MOUSEMOVE':
            self._hover = raycast_face(context, event)
            refresh_curve_arrows(self)
            context.area.tag_redraw()
            return {'RUNNING_MODAL'}
        if event.type == 'LEFTMOUSE' and event.value == 'PRESS':
            # Once both faces are known, edge clicks control the remaining twist.
            if self._source is not None and self._target is not None:
                edge_pick = None
                if self._source_edge is None:
                    edge_pick = pick_face_edge(context, event, self._source)
                    if edge_pick:
                        self._source_edge = edge_pick
                        context.workspace.status_text_set('Blender Snap: source edge selected; click TARGET edge')
                    else:
                        self.report({'WARNING'}, 'Click closer to an edge of the selected source face')
                elif self._target_edge is None:
                    edge_pick = pick_face_edge(context, event, self._target)
                    if edge_pick:
                        self._target_edge = edge_pick
                        context.workspace.status_text_set('Blender Snap: edge pair selected; press Enter to commit')
                    else:
                        self.report({'WARNING'}, 'Click closer to an edge of the selected target face')
                refresh_curve_arrows(self)
                context.area.tag_redraw()
                return {'RUNNING_MODAL'}
            pick = raycast_face(context, event)
            if pick is None:
                self.report({'WARNING'}, 'No mesh face was picked')
                return {'RUNNING_MODAL'}
            if self._source is None:
                self._source = pick
                refresh_curve_arrows(self)
                context.workspace.status_text_set('Blender Snap: source selected; click TARGET face, then press Enter')
            elif pick['object'] == self._source['object']:
                self.report({'WARNING'}, 'Pick a face on a different target object')
            else:
                self._target = pick
                refresh_curve_arrows(self)
                context.workspace.status_text_set('Blender Snap: target selected; press Enter to commit, Esc to cancel')
            context.area.tag_redraw()
            return {'RUNNING_MODAL'}
        if event.type in {'RET', 'NUMPAD_ENTER'} and event.value == 'PRESS':
            if self._source is None or self._target is None:
                self.report({'WARNING'}, 'Select a source face and a target face first')
                return {'RUNNING_MODAL'}
            settings = context.scene.maya_snap_settings
            align_source_to_target(
                self._source, self._target, settings.offset, settings.keep_rotation,
                self._source_edge, self._target_edge)
            bpy.ops.object.select_all(action='DESELECT')
            self._source['object'].select_set(True)
            context.view_layer.objects.active = self._source['object']
            return self._finish(context, cancelled=False)
        return {'PASS_THROUGH'}


class VIEW3D_PT_maya_snap(bpy.types.Panel):
    bl_label = 'Blender Snap Together'
    bl_idname = 'VIEW3D_PT_maya_snap_together'
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'Blender Snap'

    def draw(self, context):
        layout = self.layout
        settings = context.scene.maya_snap_settings
        col = layout.column(align=True)
        col.operator('view3d.maya_snap_together', icon='SNAP_ON')
        col.separator()
        col.prop(settings, 'offset')
        col.prop(settings, 'arrow_size', text='Arrow Size (1–10)', slider=True)
        col.prop(settings, 'keep_rotation')
        box = layout.box()
        box.label(text='Workflow', icon='INFO')
        box.label(text='1. Click source face')
        box.label(text='2. Click target face')
        box.label(text='3. Optional: click source edge, then target edge')
        box.label(text='4. Press Enter to snap')
        box.label(text='Esc cancels')
        box.label(text='Target stays fixed')


class MayaSnapSettings(bpy.types.PropertyGroup):
    offset: FloatProperty(
        name='Surface Offset',
        description='Distance between the selected face centers along the target normal (Blender units)',
        default=0.0,
        soft_min=-10.0,
        soft_max=10.0,
        unit='LENGTH',
    )
    # Kept for compatibility with scenes made by older releases.  The UI now
    # uses the discrete ten-step arrow_size property below.
    arrow_length: FloatProperty(
        name='Legacy Arrow Length',
        description='Legacy continuous arrow length (kept for compatibility)',
        default=2.0,
        min=0.05,
        max=20.0,
        soft_max=10.0,
        unit='LENGTH',
        options={'HIDDEN'},
    )
    arrow_size: IntProperty(
        name='Arrow Size',
        description='Discrete preview arrow size with ten steps',
        default=4,
        min=1,
        max=10,
        soft_min=1,
        soft_max=10,
    )
    keep_rotation: BoolProperty(
        name='Keep Current Rotation',
        description='Only translate the source; do not orient its face normal',
        default=False,
    )


classes = (MayaSnapSettings, VIEW3D_OT_maya_snap_together)


def _set_sidebar(enabled):
    global _sidebar_registered
    if enabled and not _sidebar_registered:
        bpy.utils.register_class(VIEW3D_PT_maya_snap)
        _sidebar_registered = True
    elif not enabled and _sidebar_registered:
        bpy.utils.unregister_class(VIEW3D_PT_maya_snap)
        _sidebar_registered = False


def _update_sidebar(self, context):
    _set_sidebar(self.use_sidebar)


class MayaSnapPreferences(bpy.types.AddonPreferences):
    bl_idname = __name__

    use_sidebar: BoolProperty(
        name="Sidebar",
        description="Show the Blender Snap tab in the 3D Viewport sidebar. "
                    "The tool stays available from the F3 search when hidden",
        default=True,
        update=_update_sidebar,
    )

    def draw(self, context):
        self.layout.prop(self, "use_sidebar")


_sidebar_registered = False
classes = classes + (MayaSnapPreferences,)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.maya_snap_settings = bpy.props.PointerProperty(type=MayaSnapSettings)
    try:
        enabled = bpy.context.preferences.addons[__name__].preferences.use_sidebar
    except KeyError:
        enabled = True
    _set_sidebar(enabled)


def unregister():
    _set_sidebar(False)
    del bpy.types.Scene.maya_snap_settings
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)



if __name__ == '__main__':
    register()
