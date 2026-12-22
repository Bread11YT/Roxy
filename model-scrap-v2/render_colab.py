import subprocess as sp
from pathlib import Path
blender = '/content/blender-4.2.9-linux-x64/blender'
def call(args):
    with sp.Popen(args, stdout=sp.PIPE, stderr=sp.STDOUT, text=True) as p:
        lines=[]
        for line in p.stdout:
            lines.append(line)
            if any(k in line for k in ('Sample 1/', 'Sample 32/', 'Sample 64/', 'Saved:', 'DEVICE', 'Error:', 'Time: 0')) and ('| Time:' not in line or 'Sample ' in line):
                print(line.strip(),flush=True)
        if p.wait():
            print(''.join(lines[-30:]))
            raise RuntimeError('Blender failed')
    return ''.join(lines)
gpu="""import bpy
prefs=bpy.context.preferences.addons['cycles'].preferences
prefs.compute_device_type='OPTIX'
prefs.refresh_devices()
for d in prefs.devices:
    d.use=d.type=='OPTIX'
    print('DEVICE',d.name,d.type,d.use)
assert any(d.use and 'T4' in d.name for d in prefs.devices)
sc=bpy.context.scene
sc.cycles.device='GPU'
"""
def render(label,opts):
    call([blender,'-b','/content/Roxy.blend','--python-exit-code','1','--python-expr',gpu+opts,'-o','/content/'+label+'_','-F','PNG','-f','1','--','--cycles-device','OPTIX'])
    assert Path('/content/'+label+'_0001.png').read_bytes()[:4] == b'\x89PNG'
render('Full', '')
render('Portrait', """sc.camera=bpy.data.objects['Portrait']
sc.render.resolution_x=1728
sc.render.resolution_y=1664
""")

