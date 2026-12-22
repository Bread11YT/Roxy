import os, subprocess as sp, pathlib, time
def run(args):
    sp.run(args, check=True)
run(['nvidia-smi','--query-gpu=name,memory.total','--format=csv'])
os.chdir('/content')
version='4.2.9'
base='blender-'+version+'-linux-x64'
binary='/content/'+base+'/blender'
if not os.path.exists(binary):
    run(['curl','-fsSL','--retry','3','-o',base+'.tar.xz','https://download.blender.org/release/Blender4.2/'+base+'.tar.xz'])
    print('Downloaded',os.stat(base+'.tar.xz').st_size,flush=True)
    run(['tar','-xf',base+'.tar.xz'])
run([binary,'--version'])

