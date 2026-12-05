import bpy, os
MIN,MAX=-12.47393,4.026069
N=1025
img=bpy.data.images.new("ramp", width=N, height=1, float_buffer=True)
px=[]
for i in range(N):
    t=i/(N-1); v=2.0**(MIN+t*(MAX-MIN)); px+=[v,v,v,1.0]
img.pixels=px
sc=bpy.context.scene; sc.view_settings.view_transform="AgX"; sc.view_settings.exposure=0
sc.render.image_settings.file_format='PNG'; sc.render.image_settings.color_mode='BW'; sc.render.image_settings.color_depth='16'
for look in ["None","AgX - Punchy","AgX - Very High Contrast","AgX - High Contrast","AgX - Medium High Contrast","AgX - Base Contrast","AgX - Medium Low Contrast","AgX - Low Contrast","AgX - Very Low Contrast"]:
    sc.view_settings.look=look
    img.save_render(os.path.join(os.path.dirname(__file__),"ramp_%s.png"%look.replace(' ','_')), scene=sc)
print("done")
