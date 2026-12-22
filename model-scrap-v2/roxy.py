"""Neo Patisserie • Blender 4.2. Run with blender -b -t 6 -P roxy.py"""
import bpy, bmesh, sys, os
from math import *
from mathutils import Vector as V, Matrix as M
from pathlib import Path

OUT = Path(__file__).resolve().parent
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.engine = 'CYCLES'
sc.cycles.samples = 64
sc.cycles.use_denoising = True
sc.cycles.max_bounces = 5
sc.render.resolution_percentage=100
sc.render.resolution_x,sc.render.resolution_y=1600,2160
sc.view_settings.view_transform='AgX'
sc.view_settings.look='AgX - Medium High Contrast'
sc.world=bpy.data.worlds.new("Twilight")
sc.world.use_nodes=True
sc.world.node_tree.nodes['Background'].inputs[0].default_value=(.31,.26,.38,1)
sc.world.node_tree.nodes['Background'].inputs[1].default_value=.47
U=.003
def point(v):return V((v[0],v[1],2200-v[2]))*U
def group(name):
    global coll
    coll=bpy.data.collections.new(name)
    sc.collection.children.link(coll)
def color(h):return tuple((int(h[i:i+2],16)/255)**2.2 for i in (0,2,4))+(1,)
def mat(name,h,r=.43,m=0,e=0,paint=False):
    a=bpy.data.materials.new(name)
    a.use_nodes=True
    a.diffuse_color=color(h)
    t=a.node_tree
    p=t.nodes.get('Principled BSDF')
    p.inputs['Base Color'].default_value=color(h)
    p.inputs['Roughness'].default_value=r
    p.inputs['Metallic'].default_value=m
    if paint:
        q=t.nodes.new('ShaderNodeVertexColor')
        q.layer_name='Paint'
        t.links.new(q.outputs[0],p.inputs[0])
    if e:
        p.inputs['Emission Color'].default_value=color(h)
        p.inputs['Emission Strength'].default_value=e
    return a
skin=mat('Peach porcelain','ffccb0',.57)
face=mat('Airbrush • blush','ffcead',.58,paint=True)
rose=mat('Rose','e6826a')
ink=mat('Espresso','381822',.56)
mouth=mat('Smile','762e34')
tongue=mat('Cherry','fc836e')
white=mat('Porcelain','fff4ea',.35)
spark=mat('Catchlight','fffadf',.24,0,2)
iris=mat('Maple • gradient','ad5319',.24,paint=True)
hair=mat('Honey','d99453',.36)
light=mat('Butterscotch','efb565',.36)
shade=mat('Caramel','a95d34',.4)
glint=mat('Champagne','ffd88b',.32)
dark=mat('Cocoa • twill','352736',.61)
leather=mat('Mocha • leather','51333a',.39)
black=mat('Graphite','241c2a',.38,.18)
brass=mat('Brushed copper','b76a3c',.33,.65)
gold=mat('Gold plate','ffb44a',.27,.65)
led=mat('Filament','ff9925',.27,.1,4.5)
neon=mat('Halo','ffc145',.21,.1,7)
milk=mat('Vanilla','ffe3ac',.53)
tan=mat('Biscuit','eda458',.54)
orange=mat('Tangerine','ff8022',.44)
crust=mat('Toasted','a24820')
bread=mat('Brioche','e77c25')
butter=mat('Butter','ffcd67')
suede=mat('Saddle','8d472a')
def obj(n,d):
    o=bpy.data.objects.new(n,d)
    coll.objects.link(o)
    return o
def mesh(n,vs,fs,a,sub=0,cols=None):
    d=bpy.data.meshes.new(n)
    d.from_pydata([point(v) for v in vs],[],fs)
    bm=bmesh.new()
    bm.from_mesh(d)
    bmesh.ops.recalc_face_normals(bm,faces=list(bm.faces))
    bm.to_mesh(d)
    bm.free()
    d.materials.append(a)
    if cols:
        att=d.color_attributes.new(name='Paint',type='FLOAT_COLOR',domain='POINT')
        for i,c in enumerate(cols):att.data[i].color=c
    for p in d.polygons:p.use_smooth=True
    o=obj(n,d)
    if sub:
        mod=o.modifiers.new('Soft edges','SUBSURF')
        mod.levels=mod.render_levels=sub
    return o
def stitch(n,rows,a,sub=0,cap=True,cols=None,loop=True):
    k=len(rows[0])
    fs=[(i*k+j,i*k+(j+1)%k,(i+1)*k+(j+1)%k,(i+1)*k+j) for i in range(len(rows)-1) for j in range(k if loop else k-1)]
    if cap:fs.extend([tuple(range(k)),tuple(range(len(rows)*k-k,len(rows)*k))])
    return mesh(n,sum(rows,[]),fs,a,sub,cols)
def ring(k=48):return [2*pi*j/k for j in range(k)]
def ell(n,p,r,a,rot=None,k=32):
    R=rot or M.Identity(3)
    rows=[]
    for i in range(k//2+1):
        t=(i*2/k-.5)*(pi-.002)
        rows.append([V(p)+R@V((r[0]*cos(u)*cos(t),r[1]*sin(u)*cos(t),r[2]*sin(t))) for u in ring(k)])
    return stitch(n,rows,a)
def box(n,p,r,b,a,R=None):
    R=R or M.Identity(3)
    vs=[V(p)+R@V((x*r[0],y*r[1],z*r[2])) for z in (-1,1) for x,y in [(1,1),(1,-1),(-1,-1),(-1,1)]]
    o=stitch(n,[vs[:4],vs[4:]],a)
    mo=o.modifiers.new('Fillet','BEVEL')
    mo.width=b*U
    mo.segments=5
    mo.harden_normals=True
    o.modifiers.new('Normals','WEIGHTED_NORMAL')
    return o
def rot(axis,t):return M.Rotation(t,3,axis)
def tube(n,ps,w,a,loop=False,poly=False):
    d=bpy.data.curves.new(n,'CURVE')
    d.dimensions='3D'
    d.bevel_depth=w*U
    d.bevel_resolution=3
    d.resolution_u=8
    d.use_fill_caps=True
    s=d.splines.new('POLY' if poly else 'BEZIER')
    s.use_cyclic_u=loop
    pts=s.points if poly else s.bezier_points
    pts.add(len(ps)-1)
    for pt,p in zip(pts,ps):
        pt.co=(*point(p),1) if poly else point(p)
        if not poly:pt.handle_left_type=pt.handle_right_type='AUTO'
        if len(p)>3:pt.radius=p[3]
    d.materials.append(a)
    return obj(n,d)
def loft(n,ps,a,sub=2,k=40):
    return stitch(n,[[(x+w*sin(t),y-d*cos(t),z) for t in ring(k)] for z,x,y,w,d in ps],a,sub)
def sweep(n,ps,a,sub=3,axis=(0,1,0),k=20):
    rows=[]
    for i,(x,y,z,w,d) in enumerate(ps):
        tangent=(V(ps[min(i+1,len(ps)-1)][:3])-V(ps[max(0,i-1)][:3])).normalized()
        side=V(axis).cross(tangent).normalized()
        front=tangent.cross(side)
        rows.append([V((x,y,z))+side*(w*sin(t))+front*(d*cos(t)) for t in ring(k)])
    return stitch(n,rows,a,sub)
def mix(a,b,f):return tuple(x*(1-f)+y*f for x,y in zip(a,b))
def interp(ps,z):
    for p,q in zip(ps,ps[1:]):
        if z<=q[0]:return mix(p,q,max(0,(z-p[0])/(q[0]-p[0])))
    return ps[-1]
sides=(-1,1)
group('01  •  Portrait')
profile=[(255,30,20,45),(284,99,4,96),(340,128,0,123),(391,128,0,128),(438,119,0,127),(465,112,0,125),(489,99,-4,114),(508,81,-12,99),(525,56,-21,86),(542,24,-36,65),(549,9,-46,48),(551,1,-55,20)]
# Blend slopes along the cheeks and jaw.
profile=[tuple(sum(interp(profile,z+j)[i] for j in range(-8,9))/17 if i else z for i in range(4)) for z in range(255,552)]
def fy(x,z):
    _,w,y,d=profile[round(z)-255]
    return y-d*sqrt(max(0,1-(x/w)**2))-10*exp(-((z-460)/9)**2-(x/8)**2)
rows=[];cols=[]
for z in range(255,552,2):
    _,w,y,d=interp(profile,z)
    row=[]
    for t in ring(144):
        x=w*sin(t)
        row.append((x,fy(x,z) if cos(t)>0 else y-d*cos(t),z))
        f=exp(-((abs(x)-72)/23)**2-((z-463)/15)**2)*.55+exp(-(x/11)**2-((z-462)/9)**2)*.27
        cols.append(mix(color('ffd0ae'),color('ff705e'),f if cos(t)>0 else 0))
    rows.append(row)
stitch('Roxy',rows,face,1,True,cols)
def patch(name,outline,c,offset,a,gradient=None,bulge=0):
    rows=[];cols=[]
    for i in range(1,17):
        row=[]
        for pt in outline:
            x,z=mix(c,pt,i/16)
            row.append((x,fy(x,z)-offset-bulge*(1-(i/16)**2),z))
            if gradient:cols.append(gradient(x,z))
        rows.append(row)
    o=stitch(name,rows,a,1,False,cols)
    # Fill centre without closing the outer edge.
    bm=bmesh.new();bm.from_mesh(o.data);bm.verts.ensure_lookup_table()
    bm.faces.new([bm.verts[i] for i in range(len(outline))])
    bmesh.ops.recalc_face_normals(bm,faces=list(bm.faces))
    bm.to_mesh(o.data);bm.free()
def disc(x,z,w,h,b=0):return [(x+w*sin(t),z+h*cos(t)+b*sin(t)) for t in ring(48)]
def stroke(name,ps,w,a,offset):
    tube(name,[(x,fy(x,z)-offset,z,r) for x,z,r in ps],w,a)
for s in sides:
    def flip(ps):return [(x*s,z) for x,z in ps]
    patch('Sclera',flip([(32,426),(37,412),(56,403),(77,404),(91,418),(85,437),(74,449),(53,450),(38,447)]),(56*s,427),2,white,bulge=3)
    patch('Amber',disc(s*56,428,18.9,21),(56*s,428),5.7,iris,lambda x,z:mix(color('39121c'),color('ffad32'),max(0,min(1,(z-418)/27))),1)
    patch('Pupil',disc(s*56,426,8,13),(56*s,426),7,ink)
    for x,z,w,h,a in [(49,418,4.3,4,spark),(64,423,1.8,1.8,spark),(54,443,5,2.2,butter),(44,437,1.6,2.3,glint),(70,435,1.4,2,butter)]:
        patch('Reflex',disc(x*s,z,w,h),(s*x,z),8,a)
    def line(ps,w,a,d):stroke('Liner',[(s*x,z,r) for x,z,r in ps],w,a,d)
    line([(30,426,.01),(40,411,.55),(61,403,1),(79,406,1.3),(91,417,1.25),(102,414,.01)],4.6,ink,9)
    line([(94,416,1),(86,436,.45),(76,448,.05)],4.2,ink,6)
    line([(75,405,1),(84,397,.01)],3.4,ink,8)
    line([(33,413,.02),(53,397,.9),(73,397,.02)],1.5,leather,3)
    line([(26,382,.1),(51,373,1),(79,374,.72),(94,383,.01)],3.3,shade,3)
    line([(36,444,.1),(50,449,.8),(74,448,.1)],1.05,ink,4)
    for x in [62,68,74]:line([(x,465,.05),(x+2,461,.8),(x+3,459,.05)],.8,rose,2)
patch('Open smile',[(-33,488),(0,485),(33,488),(25,508),(10,521),(-10,521),(-25,508)],(0,501),2,mouth)
patch('Tongue',[(-22,504),(0,499),(22,504),(15,515),(0,522),(-15,515)],(0,509),3,tongue)
patch('Teeth',[(-26,488),(0,487),(26,488),(15,493),(-15,493)],(0,490),3,white)
stroke('Lip',[(-29,491,.3),(-20,488,.8),(0,487,1),(20,488,.8),(29,491,.3)],1.6,ink,4)

group('02  •  Sugar curls')
ell('Chignon',(0,46,369),(149,133,144),shade)
ell('Crown',(0,12,326),(139,133,99),hair)
for s in sides:
    def lock(ps,a,shine=False):
        sweep('Curl',[(s*x,y,z,w,d) for x,y,z,w,d in ps],a)
        if shine and len(ps)<7:tube('Silk',[(s*x,y-d*.98,z,min(1,w/24)) for x,y,z,w,d in ps],2,glint)
    for j in range(8):
        t=(j+.4)*pi/9
        lock([(4,14,230,9,8),(77*sin(t),22-80*cos(t),246,23,18),(128*sin(t),34-121*cos(t),306,34,29),(141*sin(t),46-130*cos(t),398,32,27),(105*sin(t),54-93*cos(t),475,28,23),(38*sin(t),61,512,7,7)],hair if j%3 else shade)
    lock([(0,-65,249,8,9),(42,-101,265,33,30),(57,-131,328,28,20),(76,-125,369,13,13),(99,-98,405,1,1)],light)
    lock([(18,-57,245,7,10),(78,-93,279,33,25),(106,-103,354,28,21),(113,-87,430,19,18),(77,-97,482,.4,.4)],hair,True)
    lock([(106,-38,395,13,18),(102,-50,462,17,15),(88,-67,509,13,11),(122,-84,566,12,9),(93,-103,595,.3,.3)],light)
    lock([(112,68,313,21,32),(167,91,249,47,57),(220,112,310,65,72),(210,109,449,61,67),(190,128,530,58,57),(259,103,602,51,50),(230,118,690,32,38),(214,110,721,14,19),(237,88,744,.3,.3)],shade)
    lock([(119,51,304,20,21),(165,41,244,34,36),(231,49,298,54,53),(228,56,422,54,54),(185,55,508,58,51),(255,31,558,49,49),(295,28,597,38,38),(237,19,667,31,28),(306,15,708,13,12),(345,9,666,.3,.3)],hair,True)
    lock([(145,42,286,7,7),(182,0,247,26,29),(224,-9,313,30,28),(206,-5,400,35,27),(213,-4,471,32,29),(279,-24,541,37,32),(308,-35,593,27,27),(268,-31,652,24,21),(306,-35,693,10,10),(340,-30,678,.2,.2)],light,True)
    lock([(168,35,283,22,20),(212,32,317,42,35),(262,43,435,30,41),(230,37,481,31,34),(336,49,554,24,21),(343,47,612,13,10),(301,16,636,.3,.3)],hair)
    lock([(184,0,274,3,3),(223,-26,303,18,14),(240,-33,383,12,10),(301,-15,436,8,9),(339,6,401,.2,.2)],light)
    lock([(200,7,303,6,7),(229,28,365,10,9),(322,11,448,9,11),(293,13,499,6,6),(245,18,525,.4,.4)],light)
    lock([(169,11,345,10,15),(196,18,393,21,18),(177,22,471,18,18),(145,21,510,10,11),(164,23,556,.2,.2)],hair)
    lock([(120,14,316,6,6),(146,33,257,9,8),(175,46,215,5,4),(212,43,224,.2,.2)],shade)
    for i in range(5):
        t=i*.54-1.08
        ell('Croissant • fold',(s*(117+44*cos(t)),1,298+40*sin(t)),(25-7*t*t,42-9*t*t,19-6*t*t),orange if i%2 else butter,rot('Y',-s*t))
for ps,a in [
    ([(-3,-67,242,9,9),(-17,-127,285,41,31),(-20,-140,353,31,22),(-8,-144,388,14,10),(19,-139,413,.3,.3)],hair),
    ([(2,-67,244,7,6),(17,-132,293,34,22),(27,-145,351,23,17),(24,-138,384,10,10),(22,-137,407,.2,.2)],light),
    ([(-3,-103,258,4,4),(-18,-156,305,12,10),(-12,-165,348,8,5),(28,-154,374,.2,.2)],light)]:
    sweep('Fringe',ps,a)
for z in (375,385,395):
    tube('Bobby pin',[(97,-129,z),(114,-121,z-3),(132,-102,z-6)],2.8,gold)
group('03  •  Resonance')
for y,w,a in [(0,18,black),(-17,3,gold),(16,3,brass)]:
    tube('Headband',[(145*sin(t/30*pi),y-38,375-149*cos(t/30*pi)) for t in range(-15,16)],w,a)
def coin(p,N,r,h,a):
    N=V(N).normalized()
    sweep('Driver', [(*V(p)+N*(h*f),r,h*0+r) for f in (-1,-.96,.96,1)],a,2,(0,0,1),48)
def emblem(f,w,a):
    for s in sides:
        tube('Wheat', [f(s*x,z) for x,z in [(0,14),(12,8),(14,-6),(6,1),(0,14)]],w,a)
    tube('Seed',[f(x,z) for x,z in [(0,-1),(-5,-9),(0,-17),(5,-9)]],w,a,True)
for s in sides:
    for x,y,z,r,ang in [(132,-12,435,60,.47),(66,-117,606,50,.85)]:
        N=V((cos(ang)*s,-sin(ang),0))
        H=V((sin(ang)*s,cos(ang),0))
        P=V((x*s,y,z))
        for off,rad,h,a in [(-6,1,20,black),(11,.95,16,leather),(20,.91,12,gold),(26,.84,10,led),(32,.74,8,black)]:
            coin(P+off*N,N,r*rad,h,a)
        emblem(lambda u,v:P+41*N+H*u+V((0,0,v)),2.9,led)
    tube('Fork',[(s*151,-64,349),(s*158,-62,373),(s*149,-28,389),(s*140,0,370)],6,gold)
group('04  •  Halo')
def halo(ps,w=3,loop=False,smooth=False):
    tube('Light • outline',[(x,-109,z) for x,z in ps],w,neon,loop,not smooth)
halo([(-41,205),(-54,145),(-26,171),(0,118),(26,171),(54,145),(41,205)])
halo([(-19,169),(0,187),(19,169)],2)
for i in (0,8):halo([(-61,205+i),(-30,198+i),(0,196+i),(30,198+i),(61,205+i)],2.2,False,True)
for x,z in [(-54,145),(0,118),(54,145)]:
    halo([(x+6*sin(t),z+6*cos(t)) for t in ring(24)],2.5,True)
for s in sides:
    halo([(s*x,z) for x,z in [(81,267),(109,228),(114,191),(104,155)]],2.4,False,True)
    for x,z,dx,dz in [(90,254,37,-17),(104,234,30,-33),(113,206,17,-42),(110,171,-24,-40),(106,225,-18,-33),(112,200,-23,-31),(97,248,-5,-30)]:
        halo([(s*(x+dx*t-dz*f),z+dz*t+dx*f) for t,f in [(0,0),(.52,.12),(1,0),(.52,-.12)]],1.9,True,True)

group('05  •  Cropped hoodie')
loft('Neck',[(466,0,8,45,54),(538,0,3,38,48),(610,0,0,43,53),(651,0,0,121,79)],skin)
loft('Waist',[(828,0,2,122,85),(929,0,0,108,77),(1010,0,6,123,94),(1100,0,7,152,108)],skin)
loft('Top',[(555,0,0,47,55),(571,0,0,49,60),(601,0,0,52,62),(626,0,0,153,92),(668,0,0,154,99),(724,0,-14,151,120),(767,0,-14,149,119),(837,0,0,122,96),(905,0,0,117,85),(909,0,0,117,85)],dark)
for z in [884,902]:tube('Hem',[(122*sin(t),-89*cos(t),z) for t in ring()],4,black,True)
tube('V seam',[(-82,-111,685),(0,-137,722),(82,-111,685)],5,led,poly=True)
tube('Tab',[(0,-61,570),(0,-67,604)],4,gold)
ell('Hood',(0,86,649),(210,105,120),milk)
tube('Lining',[(191*sin(t),30-117*cos(t),598+41*cos(t)) for t in ring()],24,orange,True)
jacket=[(610,158,102,16,1.08),(648,199,132,0,.58),(696,192,147,-7,.39),(756,186,150,-4,.4),(814,180,136,0,.46),(872,197,137,0,.42),(909,191,131,0,.44),(921,181,122,0,.46),(957,180,121,0,.48)]
def jp(z,s,t=0,r=0):
    _,w,d,y,ang=interp(jacket,z)
    q=ang+t*(pi-ang)
    return (s*(w+r)*sin(q),y-(d+r)*cos(q),z)
for s in sides:
    def panel(a,start,end):
        rows=[]
        for i in range(15):
            row=[]
            for j in range(41):
                f=j/40
                row.append(jp(start(f)+(end(f)-start(f))*i/14,s,f))
            rows.append(row)
        o=stitch('Shell',rows,a,1,False,loop=False)
        o.modifiers.new('Padding','SOLIDIFY').thickness=U*6*s
    seam=lambda f:807-63*sin(pi*f)
    panel(tan,lambda f:610,seam)
    panel(milk,seam,lambda f:914)
    panel(orange,lambda f:914,lambda f:956)
    for i in range(25):
        tube('Rib',[jp(z,s,i/25,6) for z in (916,935,954)],1.45,bread)
    tube('Zip',[jp(z,s,0,3) for z in range(646,957,10)],5,black)
    for z in range(665,955,9):tube('Tooth',[jp(z,s,0,9),jp(z,s,.012,9)],2,gold)
    tube('Pocket',[jp(825,s,.053,9),jp(857,s,.135,9),jp(883,s,.215,9)],9,orange)
    tube('Hood roll',[(s*68,-150,702,.09),(s*100,-142,643,.78),(s*170,-77,592,1.1),(s*174,51,571,1.2),(s*128,125,549,1),(0,139,545,.91)],36,milk)
    ell('Eyelet',(s*111,-172,641),(10,6,10),brass)
    tube('Cord',[(111*s,-177,641),(116*s,-184,679),(133*s,-178,786)],4,milk)
    tube('Aglet',[(132*s,-178,774),(134*s,-178,795)],5,gold)
    sleeve=[(s*138,3,632,39,52),(s*179,1,673,70,79),(s*203,0,753,65,73),(s*238,-9,841,76,81)]
    if s<0:
        sleeve+=[(-266,-16,910,76,82),(-280,-41,977,77,78),(-338,-58,1046,98,89),(-353,-74,1104,76,73),(-369,-78,1144,46,48)]
        wrist=V((-392,-95,1186));axis=V((-.53,-.23,.82)).normalized()
    else:
        sleeve+=[(260,-35,879,89,95),(285,-70,899,91,86),(319,-129,872,87,87),(345,-163,822,86,79),(342,-183,787,72,72),(337,-202,751,50,50)]
        wrist=V((359,-214,723));axis=V((.42,-.27,-.87)).normalized()
    sleeve.insert(2,mix(sleeve[1],sleeve[2],.55))
    sleeve_obj=sweep('Balloon sleeve',sleeve,milk,sub=3,k=36)
    sleeve_obj.data.materials.append(tan)
    for poly in sleeve_obj.data.polygons:
        if max(poly.vertices)<108:poly.material_index=1
    sweep('Luminous tape',[(s*(219+i*.39),-6,790+i,75+i*.1,80+i*.1) for i in (0,1,16,17)],led)
    box('Patch',(s*237,-67,755),(29,10,30),7,black,rot('Y',s*.36))
    box('Trim',(s*237,-78,755),(22,2,22),2,gold,rot('Y',s*.36))
    box('Label',(s*237,-81,755),(19,2,19),2,leather,rot('Y',s*.36))
    emblem(lambda u,v:(s*(237+u),-85,755+v),1.7,led)
    sweep('Knit cuff',[(*(wrist+i*axis),54,54) for i in (-50,-49,-4,0)],orange)
    side=V((0,1,0)).cross(axis).normalized()
    for t in ring(20):
        tube('Rib',[wrist+i*axis+54*(side*cos(t)+axis.cross(side)*sin(t)) for i in (-48,-4)],1.6,bread)
    tube('Signal',[(s*171,-50,645),(s*191,-73,677),(s*209,-77,706),(s*225,-72,741)],6,led)
tube('Sleeve print • base',[(-245,-85,788),(-391,-155,1100)],21,orange)
for i,ch in enumerate('NEO PATISSERIE'):
    if ch==' ':continue
    t=i/13
    d=bpy.data.curves.new('Type','FONT')
    d.body=ch
    d.align_x=d.align_y='CENTER'
    d.size=.003*29
    d.extrude=.002
    d.materials.append(spark)
    o=obj(ch,d)
    o.location=point((-381+129*t,-173+62*t,1078-275*t))
    o.rotation_euler=(rot('Y',-1.13)@rot('X',pi/2)).to_euler()
# Gloves with individual curled fingers
ell('Peace • glove',(382,-235,673),(45,31,70),leather,rot('Y',-.43))
ell('Glove • heel',(362,-250,696),(35,26,43),leather)
for ps in [[(367,-238,651),(371,-233,600),(381,-229,528)],[(396,-236,657),(423,-233,612),(449,-228,547)],[(414,-236,652),(410,-269,640),(382,-280,660)],[(417,-238,681),(416,-266,668),(393,-276,685)],[(348,-248,691),(353,-280,662),(377,-301,657)]]:
    a,b,c=map(V,ps)
    tube('Digit',[(*a,1.4),(*b,1),(*c,.84)],10,skin)
    ell('Tip',c,(8.5,8.5,9),skin)
    tube('Half glove',[a,a.lerp(b,.82)],15,leather)
    if c.z<580:ell('Glove seam',a.lerp(b,.80),(15.3,15.3,6),black,rot('Y',-.4 if c.x>400 else -.15))
ell('Thumb base',(-428,-117,1223),(21,17,24),leather)
ell('Glove',(-422,-106,1202),(41,27,61),leather,rot('Y',-.87))
for i,(x,z) in enumerate([(-530,1237),(-512,1272),(-478,1276),(-453,1262),(-416,1263)]):
    a=V((-459+i*12,-104-4*i,1209+i*5))
    c=V((x,-125-i*3,z))
    b=a.lerp(c,.56)+V((-5 if i==4 else 5,0,2))
    tube('Digit',[(*a,1.4),(*b,1),(*c,.58)],9,skin)
    ell('Tip',c,(5,6,6),skin)
    tube('Half glove',[a,a.lerp(b,.55)],13,leather)
box('Glove tag',(-417,-134,1199),(18,4,12),3,gold,rot('Y',.75))

group('06  •  Pleats & stockings')
def pleat(z,t):
    f=(z-991)/346
    a=t*18/(2*pi)%1
    r=f*(4+16*a)
    return ((137+146*f+r)*sin(t),8-(103+92*f+r)*cos(t),z+f*(6*sin(t*3)+6*cos(t)))
for j in range(18):
    for start,end,a in [(992,1301,dark),(1301,1314,led),(1314,1338,dark)]:
        rows=[[pleat(z,(j+t)*2*pi/18) for t in (0,.01,.23,.5,.86,.985,.9999)] for z in (start,start+1,(start+end)/2,end-1,end)]
        o=stitch('Knife pleat',rows,a,1,False,loop=False)
        o.modifiers.new('Return','SOLIDIFY').thickness=U*7
    tube('Fold',[pleat(z,(j+.998)*2*pi/18) for z in (1015,1120,1250,1335)],3,black)
loft('Lining',[(1012,0,8,133,103),(1020,0,8,145,109),(1327,0,8,282,196),(1331,0,8,282,196)],black)
loft('Belt',[(978,0,3,131,100),(980,0,3,131,100),(1023,0,3,156,123),(1027,0,3,156,123)],leather)
def pretzel(f,r,a):
    tube('Pretzel',[f(x,z) for x,z in [(-17,10),(9,-13),(20,-9),(16,6),(0,13),(-16,6),(-20,-9),(-9,-13),(17,10)]],r,a)
pretzel(lambda x,z:(x,-126,1005+z),4.4,gold)
for s in sides:
    loft('Thigh',[(1100,90*s,0,76,82),(1211,99*s,0,101,101),(1325,104*s,2,96,96),(1435,106*s,-3,75,81),(1498,106*s,-11,65,71)],skin)
    leg=[(1413,106,-2,83,87),(1448,105,-4,80,83),(1540,101,-16,64,68),(1591,101,-19,60,64),(1637,105,-7,61,61),(1708,111,19,69,74),(1760,113,24,67,70),(1840,115,22,55,59),(1932,116,8,42,45),(2025,116,0,39,42)]
    loft('Stocking',[(z,s*x,y,w,d) for z,x,y,w,d in leg],dark,2,48)
    for z,h,r,a in [(1415,20,3,leather),(1447,9,1,led)]:
        loft('Garter',[(i,s*x,y,w+r,d+r) for i in (z,z+1,z+h-1,z+h) for _,x,y,w,d in [interp(leg,i)]],a,1,48)
    def track(ps,w):
        tube('Circuit',[(s*(x+(r+3)*sin(t)),y-(d+3)*cos(t),z) for z,t in ps for _,x,y,r,d in [interp(leg,z)]],w,led,poly=True)
    track([(1453,.64),(1540,.65),(1570,1.2),(1637,1.21),(1708,1.08),(1741,.54),(1760,.54),(1840,.54),(1892,.54)],1.9)
    track([(1450,.94),(1500,.94),(1517,1.28),(1450,1.28)],1.5)
    for z in (1840,1852,1886):
        _,x,y,r,d=interp(leg,z)
        ell('Diode',(s*(x+(r+3)*sin(.54)),y-(d+3)*cos(.54),z),(3,3,3),led)
group('07  •  High tops')
for s in sides:
    R=rot('Z',s*.14)
    def shoe(x,y,z):return V((s*116,0,0))+R@V((x,y,z))
    def sole(ps,a):
        rows=[]
        for z,y,w,d in ps:
            rows.append([shoe(w*copysign(abs(sin(t))**.78,sin(t)),y-d*copysign(abs(cos(t))**.78,cos(t)),z) for t in ring()])
        stitch('Trainer',rows,a,2)
    sole([(2147,-64,78,147),(2154,-65,85,154),(2192,-65,84,154),(2200,-65,79,148),(2200,-65,76,145)],led)
    sole([(2120,-64,77,143),(2145,-65,83,154),(2155,-65,84,154),(2159,-65,82,152)],orange)
    sole([(1941,1,62,68),(1942,0,66,72),(2041,0,66,75),(2072,-25,71,99),(2105,-57,76,143),(2141,-65,80,152),(2152,-65,79,151)],tan)
    ell('Toe cap',shoe(0,-139,2113),(74,78,39),milk,R)
    tube('Collar',[shoe(60*sin(t),-63*cos(t),1954) for t in ring()],12,milk,True)
    box('Tongue',shoe(0,-72,2003),(40,15,72),13,milk,R@rot('X',.19))
    box('Badge',shoe(0,-85,1969),(21,6,13),5,orange,R)
    tube('Velcro',[shoe(66*sin(t),-97*cos(t),2028) for t in [i*.1 for i in range(-16,17)]],17,milk)
    for i in range(4):
        y=-102-i*19
        z=2048+i*13
        for sign in sides:
            tube('Lace',[shoe(-35,y+5,z+4*sign),shoe(0,y-12,z-4),shoe(35,y+5,z-4*sign)],5,white)
    for e in sides:
        ell('Heel',shoe(e*68,-4,2093),(11,46,50),orange,R)
        ell('Heel light',shoe(e*74,-5,2092),(9,33,41),led,R)

group('08  •  Toast & baguette')
sweep('Sling',[(125,130,658,18,5),(131,0,607,18,5),(110,-129,643,18,6),(68,-163,747,18,6),(0,-151,863,18,6),(-87,-142,1013,18,6),(-136,-172,1089,18,6)],leather)
sweep('Sling • rear',[(125,130,650,18,5),(0,148,820,18,5),(-157,112,1008,18,6),(-209,-55,1095,18,6)],leather)
for z in (750,775,826):
    box('Buckle',(65-(z-750)*.54,-174,z),(23,7,6),3,brass if z!=775 else black,rot('Y',-.51))
R=rot('Y',-.23)@rot('Z',-.21)
def bag(x,y,z):return V((-221,-186,1117))+R@V((x,y,z))
for x in (-61,61):
    tube('D ring',[bag(x+14*sin(t),4,-92+19*cos(t)) for t in ring()],4,gold,True)
tube('Link',[(-157,112,1008),(-189,-57,925),(-269,-160,961),bag(-61,4,-101)],12,leather)
tube('Link',[(-87,-142,1013),(-111,-155,1054),bag(61,4,-101)],14,leather)
box('Lunchbox',bag(0,0,0),(77,43,93),23,suede,R)
box('Crust',bag(0,-35,-1),(73,21,89),20,crust,R)
box('Toast',bag(0,-48,0),(66,14,80),13,butter,R)
for x in (-30,30):
    ell('Crust',bag(x,-34,-67),(47,22,33),crust,R)
    ell('Toast',bag(x,-48,-67),(40,14,25),butter,R)
box('Screen',bag(0,-63,-1),(40,6,45),5,leather,R)
for i in range(-5,6):
    for j in range(-5,6):
        on=(abs(i)==3 and j in (-2,-1)) or (abs(i)==2 and j==1) or (abs(i)<2 and j==2)
        box('Pixel',bag(6.8*i,-69,7*j),(3,1,3),.6,neon if on else dark,R)
for x,z,r in [(-49,-59,4),(-34,-67,6),(-50,-46,3),(36,58,6),(46,51,3),(53,-57,5),(-54,39,4)]:
    ell('Crumb',bag(x,-62,z),(r,1,r),tan,R)
R=rot('Y',.204)@rot('Z',.38)
def hol(x,y,z):return V((244,-142,1264))+R@V((x,y,z))
sweep('Scabbard',[(*hol(0,0,z),r,r*.9) for z,r in [(-143,61),(-138,61),(125,57),(165,52),(170,35)]],leather)
for z,r,a in [(-128,61,led),(-68,63,black),(134,56,led)]:
    tube('Rim',[hol(r*sin(t),r*.91*cos(t),z) for t in ring()],6 if a==led else 21,a,True)
box('Clasp',hol(0,-70,-64),(33,12,38),10,black,R)
pretzel(lambda x,z:hol(x,-84,z-65),2.8,gold)
tube('Charging strip',[hol(0,-56,-30),hol(0,-54,90)],4,led)
sweep('Baguette',[(*hol(0,0,z),r,r) for z,r in [(-305,6),(-301,22),(-276,40),(-205,46),(-138,47),(-72,41)]],bread,2,(0,1,0),36)
for zz in (-253,-192,-142):
    sweep('Score',[(*hol(x,y,z+zz),r,r*.6) for x,y,z,r in [(26,-28,-30,.2),(17,-42,-11,9),(0,-46,0,13),(-18,-43,13,9),(-30,-29,26,.3)]],butter)
tube('Tether',[(95,-88,1011),(135,-158,1099),(212,-165,1163)],13,leather)
tube('Trim',[(95,-101,1011),(135,-171,1099),(212,-178,1163)],3,led)

group('09  •  Display plinth')
base=mat('Plum • lacquer','302337',.31,.33)
bg=mat('Midnight','201932',.72)
loft('Podium',[(2200,0,-44,402,402),(2200,0,-44,421,421),(2210,0,-44,428,428),(2249,0,-44,428,428),(2255,0,-44,414,414)],base,2,128)
for z,r,w,a in [(2200,384,3,gold),(2220,428,4,led),(2242,427,5,brass)]:
    tube('Rim',[(r*sin(t),r*cos(t)-44,z) for t in ring(96)],w,a,True)
stitch('Cyclorama',[[(x,y,z) for x in (-9000,9000)] for y,z in [(-8000,2255),(0,2255),(900,2255),(1370,2195),(1750,1750),(1810,1150),(1810,-8000)]],bg,3,False,loop=False)

group('10  •  Photo studio')
def camera(name,x,z,span,ang,tilt):
    d=bpy.data.cameras.new(name)
    d.type='ORTHO'
    d.ortho_scale=span*U
    o=obj(name,d)
    direction=V((sin(ang)*cos(tilt),-cos(ang)*cos(tilt),sin(tilt)))
    o.location=point((x,0,z))+direction*12
    o.rotation_euler=(-direction).to_track_quat('-Z','Y').to_euler()
    return o
hero=camera('Full length',-20,1152,2360,.19,.066)
close=camera('Portrait',0,560,1220,-.28,.04)
sc.camera=hero
for screen in bpy.data.screens:
    for ar in screen.areas:
        if ar.type=='VIEW_3D':
            space=ar.spaces.active
            space.overlay.show_overlays=False
            space.shading.color_type='MATERIAL'
            space.region_3d.view_perspective='CAMERA'
            space.region_3d.view_camera_zoom=9
            space.region_3d.view_location=(0,0,3.1)
            space.region_3d.view_distance=10
def area(name,p,target,r,power,tint):
    d=bpy.data.lights.new(name,'AREA')
    d.energy=power
    d.shape='DISK'
    d.size=r
    d.color=color(tint)[:3]
    o=obj(name,d)
    o.location=point(p)
    o.rotation_euler=(point(target)-o.location).to_track_quat('-Z','Y').to_euler()
area('Softbox',(-960,-1280,-600),(0,0,740),5,438,'ffe0c4')
area('Bounce',(990,-1200,810),(0,0,1150),4,218,'c6d9ff')
area('Honey rim',(600,860,180),(0,0,840),3,740,'ffc263')
area('Violet rim',(-800,400,1300),(0,0,970),2.5,390,'bcafff')
area('Eye light',(-80,-820,508),(0,0,410),2.5,44,'ffeeda')
area('Backdrop',(0,930,1100),(0,1800,910),3,430,'b789fa')
sc.use_nodes=True
t=sc.node_tree
t.nodes.clear()
rl=t.nodes.new('CompositorNodeRLayers')
gl=t.nodes.new('CompositorNodeGlare')
gl.glare_type='FOG_GLOW'
gl.quality='HIGH'
gl.threshold=1.6
gl.size=7
gl.mix=-.33
co=t.nodes.new('CompositorNodeComposite')
t.links.new(rl.outputs[0],gl.inputs[0])
t.links.new(gl.outputs[0],co.inputs[0])
bpy.context.preferences.filepaths.save_version=0
if '--test' in sys.argv or '--face' in sys.argv:
    if '--face' in sys.argv:
        sc.camera=close
        close.data.ortho_scale=.003*880
        close.location.z+=.33
        sc.render.resolution_x,sc.render.resolution_y=760,820
    else:sc.render.resolution_x,sc.render.resolution_y=680,918
    sc.cycles.samples=3
    sc.render.filepath=str(OUT/'test.png')
    bpy.ops.render.render(write_still=True)
else:
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT/'Roxy.blend'),compress=True)

