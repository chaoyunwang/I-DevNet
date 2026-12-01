"""Blender 3.6 / 4.x+ compatibility helpers."""

from __future__ import annotations

try:
    import bpy  # type: ignore
except ImportError:  # Allow pure-Python helpers (e.g. hex_to_rgb) to be tested outside Blender
    bpy = None  # type: ignore


def get_addon_prefs(context):
    """Retrieve PatchDevPreferences safely across Blender 3.x add-ons and 4.2+/5.x Extensions."""
    if context is None:
        return None
    prefs_root = getattr(context, "preferences", None)
    if prefs_root is None:
        return None
    addons = getattr(prefs_root, "addons", None)
    if addons is None:
        return None

    candidates = []
    if __package__:
        candidates.append(__package__)
        candidates.append(__package__.split(".")[0])
    candidates.append("patch_dev_addon")

    for key in candidates:
        if key:
            addon = addons.get(key)
            if addon is not None:
                return addon.preferences

    for key in addons.keys():
        if key == "patch_dev_addon" or key.endswith(".patch_dev_addon"):
            addon = addons.get(key)
            if addon is not None:
                return addon.preferences
    return None


def localview_toggle(context, area, frame_selected: bool = True) -> None:
    """Toggle 3D viewport local view cleanly across Blender 3.2+ and 4.x+."""
    space = area.spaces.active
    region = next((r for r in area.regions if r.type == "WINDOW"), area.regions[-1])
    if hasattr(context, "temp_override"):
        with context.temp_override(area=area, region=region, space_data=space):
            bpy.ops.view3d.localview(frame_selected=frame_selected)
    else:
        override = {"area": area, "region": region, "space_data": space}
        bpy.ops.view3d.localview(override, frame_selected=frame_selected)


def exit_all_local_views(context) -> None:
    """Exit local view on every 3D viewport in the active screen."""
    for area in context.screen.areas:
        if area.type == "VIEW_3D":
            for space in area.spaces:
                if space.type == "VIEW_3D" and space.local_view:
                    localview_toggle(context, area, frame_selected=False)


def find_sorted_3d_views(context):
    """Sort 3D viewports top-to-bottom, left-to-right."""
    views = [(area, area.x, area.y + area.height) for area in context.screen.areas if area.type == "VIEW_3D"]
    tolerance = 10
    views.sort(key=lambda v: (-v[2], v[1]))
    for i in range(len(views) - 1):
        if abs(views[i][2] - views[i + 1][2]) < tolerance:
            views[i + 1] = (views[i + 1][0], views[i + 1][1], views[i][2])
    views.sort(key=lambda v: (-v[2], v[1]))
    return [v[0] for v in views]


def get_or_create_color_layer(mesh, name: str = "Col"):
    """Support both Blender 3.x vertex_colors and Blender 4.x color_attributes."""
    if hasattr(mesh, "color_attributes"):
        layer = mesh.color_attributes.get(name)
        if layer is None:
            layer = mesh.color_attributes.new(name=name, type="BYTE_COLOR", domain="CORNER")
        return layer
    if name not in mesh.vertex_colors:
        mesh.vertex_colors.new(name=name)
    return mesh.vertex_colors[name]


def remove_objects_by_name(names) -> None:
    """Safely unlink and delete temporary objects and meshes."""
    for name in names:
        obj = bpy.data.objects.get(name)
        if obj is not None:
            bpy.data.objects.remove(obj, do_unlink=True)
        mesh = bpy.data.meshes.get(name)
        if mesh is not None:
            bpy.data.meshes.remove(mesh, do_unlink=True)


def hex_to_rgb(hex_color: str) -> tuple[float, float, float]:
    """Convert ``#RRGGBB`` hex color string to normalized ``(r, g, b)`` floats in ``[0, 1]``."""
    h = hex_color.lstrip("#")
    if len(h) != 6:
        return (0.5, 0.7, 0.85)
    return (int(h[0:2], 16) / 255.0, int(h[2:4], 16) / 255.0, int(h[4:6], 16) / 255.0)
