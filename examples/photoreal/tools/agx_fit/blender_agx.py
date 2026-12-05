import bpy, sys, os
sys.path.insert(0, os.path.dirname(__file__))
from patches import patches
P=patches(); n=len(P)
img=bpy.data.images.new("chart", width=n, height=1, float_buffer=True)
px=[]
for _,_,c in P: px+= [c[0],c[1],c[2],1.0]
img.pixels=px
sc=bpy.context.scene
for look in ["None","AgX - Punchy","AgX - Very High Contrast","AgX - High Contrast","AgX - Medium High Contrast","AgX - Base Contrast","AgX - Medium Low Contrast","AgX - Low Contrast","AgX - Very Low Contrast"]:
    sc.view_settings.view_transform="AgX"; sc.view_settings.look=look; sc.view_settings.exposure=0
    sc.render.image_settings.file_format='PNG'; sc.render.image_settings.color_depth='16'
    out=os.path.join(os.path.dirname(__file__), "blender_%s.png"%look.replace(' ','_'))
    img.save_render(out, scene=sc)
print("done")
