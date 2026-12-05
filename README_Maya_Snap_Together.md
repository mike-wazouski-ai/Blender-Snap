# Blender Snap Together

Compatible target: Blender 3.5 and newer.

## Install

1. In Blender, open **Edit > Preferences > Add-ons > Install**.
2. Select the addon ZIP package.
3. Enable **Blender Snap Together**.
4. In the 3D Viewport press **N**, open the **Blender Snap** tab, and click **Blender Snap Together**.

## Use

1. Click a face on the object that should move (SOURCE).
2. Click a face on the object that should stay fixed (TARGET).
3. Optionally click one edge on the selected source face, then one edge on the selected target face. These two edges define the twist around the face normal and are aligned parallel to each other.
   The selected source edge is highlighted white and the selected target edge orange, with a thin dark border for contrast. Highlights remain visible while picking until Enter or Esc. Version 1.1.1 uses a pixel overlay compatible with old and new shader names.
4. Direction arrows appear on both selected faces.
5. Press **Enter** (or Numpad Enter) to commit the snap and return to normal Blender mode. The source face normal is rotated to point opposite the target face normal, so the two faces meet back-to-back. If no edge pair is selected, the tool uses face-normal alignment only.
4. Press **Esc** or right-click to cancel a pending pick.

`Arrow Size (1–10)` controls the preview arrow size using ten discrete slider marks.

`Surface Offset` moves the source along the target normal. Use a small positive value if you want a gap, or a negative value if the faces need to overlap.

`Keep Current Rotation` disables orientation matching and only moves the source face center to the target face center.

## Notes

- The tool works in Object Mode and does not alter mesh topology.
- The target object remains fixed.
- Edge selection is projected against the already selected polygon, so an edge can be chosen even when the other object is closer to the mouse ray.


## Credits

Creative Editor: Hai Dang Phung Ba
