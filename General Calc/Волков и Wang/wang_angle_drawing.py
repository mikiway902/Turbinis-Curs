"""Full-size annotated drawing of the selected Wang stator and rotor contours."""
from collections import Counter
from pathlib import Path

import ezdxf
from ezdxf import zoom
from ezdxf.addons.drawing import Frontend, RenderContext
from ezdxf.addons.drawing.config import BackgroundPolicy, Configuration
from ezdxf.addons.drawing.matplotlib import MatplotlibBackend
from ezdxf.enums import TextEntityAlignment
import matplotlib.pyplot as plt
import numpy as np


SECTIONS = ('Втулка', 'Среднее сечение', 'Периферия')
ANGLE_LAYERS = ('ANG_FLOW_IN','ANG_METAL_IN','ANG_INCIDENCE','ANG_METAL_OUT','ANG_FLOW_OUT',
                'ANG_DEVIATION','ANG_STAGGER','ANG_CHI','ANG_WEDGE_IN','ANG_WEDGE_OUT',
                'ANG_BACK','ANG_THROAT','ANG_TURN_METAL','ANG_TURN_FLOW')
COLORS = {'FLOW': (39, 120, 144), 'METAL': (176, 93, 34), 'AXES': (132, 144, 151),
          'CHORD_RAY': (104, 120, 130),
          'EDGE_TANGENTS': (121, 112, 90), 'SHEET': (158, 168, 177),
          'CAMBER': (159, 48, 101), 'CHORD': (102, 122, 132), 'THROAT': (55, 115, 145),
          'D_MAX': (173, 105, 46), 'ADJACENT_PROFILE': (15, 103, 87),
          'PITCH_DIM': (15, 103, 87), 'VELOCITY_C': (30, 83, 117),
          'VELOCITY_W': (125, 64, 36), 'VELOCITY_U': (15, 103, 87),
          'VELOCITY_ANGLES': (62, 68, 75)}


def unit(vector):
    return vector / np.linalg.norm(vector)


def angle_between(first, second):
    a, b = unit(first), unit(second)
    return np.degrees(np.arctan2(abs(a[0]*b[1] - a[1]*b[0]), np.dot(a, b)))


def formatted(value):
    return f'{value:.3f}'.replace('.', ',')


def read_sections(model):
    """The validated DXF writes each section starting with its full-size chord."""
    sections = []
    for entity in list(model):
        if entity.dxftype() == 'TEXT':
            model.delete_entity(entity)
            continue
        if entity.dxf.layer == 'CHORD':
            sections.append([])
        sections[-1].append(entity)
    expected = Counter(CHORD=1, CAMBER=1, PROFILE=7, ADJACENT_TE=2, D_MAX=1, THROAT=1)
    if len(sections) != 6 or any(Counter(e.dxf.layer for e in part) != expected for part in sections):
        raise ValueError('Ожидались шесть контуров Wang с хордами и средними линиями')
    return sections


def text(model, x, y, value, height=2.1, layer='ANGLE_TEXT', right=False):
    obj = model.add_text(value, dxfattribs={'height': height, 'layer': layer, 'style': 'SectionText'})
    obj.set_placement((x, y), align=TextEntityAlignment.RIGHT if right else TextEntityAlignment.LEFT)
    return obj


def line(model, start, end, layer):
    return model.add_line(start, end, dxfattribs={'layer': layer})


def polar_angle(direction):
    return np.degrees(np.arctan2(direction[1], direction[0])) % 360


def degree_arc(model, at, first, second, radius, label, expected, layer, label_offset=None):
    """An editable minor arc, checked against the scalar angle from the calculation."""
    np.testing.assert_allclose(angle_between(first, second), abs(expected), atol=1.e-7, rtol=0)
    if abs(expected) < 1.e-8:
        return None
    start, end = polar_angle(first), polar_angle(second)
    if (end-start) % 360 > 180:
        start, end = end, start
    arc = model.add_arc(at, radius, start, end, dxfattribs={'layer': layer})
    if label_offset is not None:
        pos = at + radius*unit(unit(first)+unit(second)) + label_offset
        text(model, *pos, label, 1.65, layer)
    return arc


def add_neighbor(model, group, rear, pitch, hand):
    shift = np.array([hand*pitch, 0.])
    adjacent_arcs = []
    for entity in group:
        if entity.dxf.layer != 'PROFILE':
            continue
        copy = entity.copy()
        copy.dxf.layer = 'ADJACENT_PROFILE'
        copy.translate(*shift, 0)
        model.add_entity(copy)
        if copy.dxftype() == 'ARC':
            adjacent_arcs.append(copy)

    # The source records just the two trailing-edge arcs of this same neighbor.
    # Confirm the side of the passage and remove the coincident fragments.
    for guide in (e for e in group if e.dxf.layer == 'ADJACENT_TE'):
        assert any(guide.start_point.isclose(arc.start_point) and
                   guide.end_point.isclose(arc.end_point) and
                   guide.dxf.center.isclose(arc.dxf.center) for arc in adjacent_arcs)
        model.delete_entity(guide)

    a, b = sorted((rear, rear+shift), key=lambda point: point[0])
    dim = model.add_linear_dim(
        base=(a[0], a[1]-2.45), p1=a, p2=b, angle=0, dimstyle='Standard', text='t = <>',
        override={'dimtxt':1.3, 'dimasz':.65, 'dimgap':.25, 'dimexe':.55,
                  'dimexo':.35, 'dimdec':3, 'dimrnd':.001, 'dimzin':0, 'dimdsep':44},
        dxfattribs={'layer':'PITCH_DIM'})
    dim.render()


def geometry(model, group, p, throat_deg, index, column_center):
    stator = p['row']=='СА2'
    hand = 1 if stator else -1
    column, row = index % 3, index // 3
    x, top = column_center-68, 254 - 113*row
    front = np.array([x+(43 if stator else 26), top-39.])
    chord_entity = group[0]
    offset = front - np.array(chord_entity.dxf.start)[:2]
    for entity in group:
        entity.translate(*offset, 0)
    rear = np.array(chord_entity.dxf.end)[:2]
    along = unit(rear-front)
    chord = np.subtract(p['te'], p['le'])
    np.testing.assert_allclose(rear-front,[hand*chord[1],-chord[0]],atol=1.e-8,rtol=0)
    add_neighbor(model, group, rear, p['pitch_mm'], hand)

    circ = np.array([float(hand),0.])
    def direction(angle, outlet=False):
        radians=np.deg2rad(angle)
        return np.array([(-hand if outlet else hand)*np.cos(radians), -np.sin(radians)])
    inflow, inmetal = direction(p['in_flow']), direction(p['in_metal'])
    outflow, outmetal = direction(p['out_flow'],True), direction(p['out_metal'],True)
    insuction = direction(p['in_metal']-p['wedge_in'])
    outsuction = direction(p['out_metal']-p['wedge_out'],True)
    throat_tangent = direction(90+p['throat_tangent_deg'],True)
    effective = direction(throat_deg,True)

    # Reference directions at the edge points, parallel to the physical tangents.
    for point in (front, rear):
        line(model, point-23*circ, point+21*circ, 'AXES')
    line(model, front+[0,24], front+[0,-7], 'AXES')
    line(model, front, front-20*along, 'CHORD_RAY')
    for origin, vector, length, layer in (
        (front,-inflow,24,'FLOW'), (front,-inmetal,25,'METAL'),
        (front,-insuction,21,'EDGE_TANGENTS'), (rear,outflow,23,'FLOW'),
        (rear,outmetal,20,'METAL'), (rear,outsuction,17,'EDGE_TANGENTS'),
        (rear,throat_tangent,14,'EDGE_TANGENTS')):
        line(model, origin, origin+length*vector, layer)

    # Metal/flow outlet angles differ by less than two degrees. Use separate
    # radii and a numerical column so that even the smallest spans remain legible.
    sym = 'α' if stator else 'β'
    i, o = (0,1) if stator else (1,2)
    incoming, leaving = f'{sym}{i}', f'{sym}{o}'
    inc, dev = p['in_metal']-p['in_flow'], p['out_flow']-p['out_metal']
    gamma = np.degrees(np.arctan2(chord[0],-chord[1]))
    chi = 180-gamma-p['in_flow']
    back = 90+p['throat_tangent_deg']-(p['out_metal']-p['wedge_out'])
    metal_turn, flow_turn = 180-p['in_metal']-p['out_metal'], 180-p['in_flow']-p['out_flow']

    # Auxiliary pole for the turning and effective angles, with the same directions
    # and handedness as the cross-section. Its arms are dimensionless references.
    aux = np.array([x+35., top-81.])
    for vec, length, layer in [(inflow,9.,'FLOW'),(outflow,12.,'FLOW'),
                               (inmetal,8.,'METAL'),(outmetal,10.,'METAL'),
                               (-circ,14.,'AXES'),(effective,14.,'EDGE_TANGENTS')]:
        line(model, aux, aux+length*vec, layer)

    # label, description, signed value, vertex, legs, radius and optional symbol offset.
    angular = [
        (incoming,'Поток на входе',p['in_flow'],front,-circ,-inflow,5.,[-4.0 if stator else 1.6, .7]),
        (incoming+'л','Металл на входе',p['in_metal'],front,-circ,-inmetal,9.,[-5.7 if stator else 1.6,.6]),
        ('i'+str(i),'Угол атаки',inc,front,-inflow,-inmetal,17.5,[1.1,1.3]),
        (leaving+'л','Металл на выходе',p['out_metal'],rear,-circ,outmetal,5.,None),
        ('δ'+str(o),'Поток на выходе',p['out_flow'],rear,-circ,outflow,8.5,None),
        ('Δ'+str(o),'Отставание',dev,rear,outmetal,outflow,18.,None),
        ('γ','Установка хорды',gamma,front,circ,-along,8.,[1.2 if stator else -3.2,.9]),
        ('χ','Хорда и поток на входе',chi,front,-along,-inflow,13.,[.7,1.0]),
        ('ωвх','Заострение на входе',p['wedge_in'],front,-insuction,-inmetal,20.,None),
        ('ωвых','Заострение на выходе',p['wedge_out'],rear,outsuction,outmetal,14.7,None),
        ('γз','Затылочный угол',back,rear,outsuction,throat_tangent,11.8,None),
        (sym+'эф','Угол по горлу',throat_deg,aux,-circ,effective,12.5,None),
        ('Θл','Поворот по металлу',metal_turn,aux,inmetal,outmetal,4.0,None),
        ('Θп','Поворот потока',flow_turn,aux,inflow,outflow,7.0,None),
    ]
    text(model,x+2,top-5,f"{p['row']}  /  {SECTIONS[column]}",3.)
    text(model,x+13,top-73,'Поворот и угол по горлу',1.8)
    text(model,x+3,top-98, f"Хорда  {formatted(np.linalg.norm(chord))} мм",2.)
    text(model,x+3,top-104, f"Горло  {formatted(p['throat_mm'])} мм",2.)
    text(model,x+37,top-98,f"Осевая проекция  {formatted(chord[0])} мм",1.85)
    text(model,x+37,top-104,f"Шаг  {formatted(p['pitch_mm'])} мм",1.85)
    checks=[]
    for j,(label,description,value,at,v,w,r,offset) in enumerate(angular):
        layer = ANGLE_LAYERS[j]
        arc=degree_arc(model,at,v,w,r,label,value,layer,offset)
        y = top-15-5.8*j
        text(model,x+70,y,label,2.1,layer)
        if label == 'δ'+str(o):
            description += '  '+leaving
        text(model,x+82,y,description,1.93)
        value_text = formatted(value)+'°'
        placed = text(model,x+132,y,value_text,2.1,layer,right=True)
        checks.append((arc.dxf.handle if arc is not None else None,placed.dxf.handle,value))

    # Identify the very close outlet angles with staggered callouts outside the fan.
    for j, yoff in [(3, -4.8), (4, -10.0), (5, -16.0)]:
        label, _, value, _, v, w, radius, _ = angular[j]
        anchor = rear + radius*unit(v+w)
        side = 1 if stator else -1
        elbow = rear + [side*(4 if j==3 else 6), yoff]
        end = elbow + [side*2.,0.]
        line(model,anchor,elbow,ANGLE_LAYERS[j])
        line(model,elbow,end,ANGLE_LAYERS[j])
        text(model,end[0]+side*.6,end[1]-.65,label+' = '+formatted(value)+'°',
             1.65,ANGLE_LAYERS[j],right=not stator)
    for j, sign in [(0,-1),(1,1)]:
        label, _, value, _, _, vec, _, _ = angular[j]
        end = front + (24 if j==0 else 25)*vec
        elbow = np.array([x+(20 if j==0 else 48),top-(15 if j==0 else 12)])
        line(model,end,elbow,ANGLE_LAYERS[j])
        text(model,elbow[0]+sign*.6,elbow[1]+.5,label+' = '+formatted(value)+'°',
             1.65,ANGLE_LAYERS[j],right=j==0)
    return checks


def triangle_arrow(model, start, end, symbol, index, fraction, offset):
    layer = 'VELOCITY_'+symbol
    delta = end-start
    tangent = unit(delta)
    normal = np.array([-tangent[1], tangent[0]])
    shaft = line(model,start,end,layer)
    base = end - 7*tangent
    model.add_solid([end, base+1.5*normal, base-1.5*normal], dxfattribs={'layer':layer})
    # Keep lettering upright when a vector points to the left or straight down.
    rotation = (polar_angle(tangent)+90) % 180-90
    if np.isclose(rotation,-90):
        rotation=90.
    normal = np.array([-np.sin(np.radians(rotation)), np.cos(np.radians(rotation))])
    value = np.linalg.norm(delta)
    label = ('u' if symbol=='U' else symbol) + index + f' = {value:.2f} м/с'.replace('.',',')
    note = model.add_text(label,dxfattribs={'layer':layer, 'height':5., 'rotation':rotation,
                                            'style':'SectionText'})
    note.set_placement(start + fraction*delta + offset*normal,align=TextEntityAlignment.MIDDLE_CENTER)
    return shaft.dxf.handle


def draw_triangles(model, velocity_sections, centers):
    checks=[]
    for column, ((pair, flow_angles), center) in enumerate(zip(velocity_sections,centers,strict=True)):
        points = np.vstack(pair)
        pole = np.array([center-(points[:,0].min()+points[:,0].max())/2, -56.])
        title = 'Треугольники скоростей  /  '+SECTIONS[column]
        text(model,center-150,-15,title,8.5)
        line(model,pole+[-178,0],pole+[178,0],'AXES')
        for station, (vertices, angles) in enumerate(zip(pair,flow_angles,strict=True)):
            o, c, w = vertices + pole
            np.testing.assert_allclose(o,pole,rtol=0,atol=1.e-9)
            index = str(station+1)
            handles = [triangle_arrow(model,o,c,'C',index,.70,7.),
                       triangle_arrow(model,o,w,'W',index,.71,-7. if station==0 else 7.),
                       triangle_arrow(model,w,c,'U',index,.50,-8.)]
            angle_ref = np.array([-1.,0.]) if station==0 else np.array([1.,0.])
            angle_checks=[]
            for sym,tip,radius,expected in zip(('α','β'),(c,w),
                                                ((146.,79.) if station==0 else (79.,146.)),angles,strict=True):
                actual = angle_between(angle_ref,tip-o)
                # The radial solver interpolates angles and velocity components independently.
                np.testing.assert_allclose(actual,expected,rtol=0,atol=.002)
                arc=degree_arc(model,o,angle_ref,tip-o,radius,sym,actual,'VELOCITY_ANGLES')
                label=f'{sym}{index} = {expected:.2f}°'.replace('.',',')
                note=model.add_text(label,dxfattribs={'layer':'VELOCITY_ANGLES','height':5.,'style':'SectionText'})
                note.set_placement(o+radius*angle_ref+[0,3.8],align=TextEntityAlignment.CENTER)
                angle_checks.append((arc.dxf.handle if arc is not None else None,actual))
            checks.append((handles, vertices, angle_checks))
    return checks


def preview(doc, path, width, bottom):
    config = Configuration(background_policy=BackgroundPolicy.WHITE, min_lineweight=.13)
    height = 297-bottom
    fig = plt.figure(figsize=(width/50,height/50),facecolor='white')
    ax = fig.add_axes((0,0,1,1))
    Frontend(RenderContext(doc),MatplotlibBackend(ax, adjust_figure=False),config=config).draw_layout(doc.modelspace())
    ax.set(xlim=(0,width),ylim=(bottom,297),aspect='equal'); ax.set_axis_off()
    fig.savefig(path,dpi=180,facecolor='white')
    plt.close(fig)


def write(source, sections, measured, destination, *, velocity_sections):
    doc=ezdxf.readfile(source)
    model=doc.modelspace()
    groups=read_sections(model)
    doc.header['$MEASUREMENT']=1
    doc.header['$LUPREC']=doc.header['$AUPREC']=3
    for name,color in COLORS.items():
        if name not in doc.layers:
            doc.layers.new(name,dxfattribs={'lineweight':13})
        doc.layers.get(name).rgb=color
    doc.layers.get('ADJACENT_PROFILE').dxf.lineweight=35
    for name in ('VELOCITY_C','VELOCITY_W','VELOCITY_U'):
        doc.layers.get(name).dxf.lineweight=50
    doc.layers.new('ANGLE_TEXT',dxfattribs={'color':7,'lineweight':18})
    for name in ANGLE_LAYERS:
        doc.layers.new(name,dxfattribs={'color':7,'lineweight':13})
    doc.layers.get('CHORD_RAY').dxf.linetype='DASHED'
    doc.layers.get('CHORD_RAY').dxf.lineweight=13

    extents=[np.vstack(pair) for pair,_ in velocity_sections]
    if len(extents)!=3:
        raise ValueError('Нужны входные и выходные треугольники трёх сечений')
    col_width=10*np.ceil((max(np.ptp(v[:,0]) for v in extents)+60)/10)
    centers=(np.arange(3)+.5)*col_width
    width=3*col_width
    bottom=10*np.floor((-56+min(v[:,1].min() for v in extents)-35)/10)
    middle=centers[1]-210
    text(model,middle+10,282,'СА2 и РК2   /   Профили и углы',5.0)
    text(model,middle+410,283,'Wang     ·     1:1     ·     мм',3.3,right=True)
    text(model,middle+10,272,'Осевая координата направлена вниз. Углы потока и металла отсчитаны от окружной оси.',2.35)
    for x,label,layer in [(10,'Профиль','PROFILE'),(55,'Средняя линия','CAMBER'),(113,'Хорда','CHORD_RAY'),
                          (153,'Поток','FLOW'),(194,'Металл','METAL'),(237,'Касательные к спинке','EDGE_TANGENTS'),
                          (327,'Соседняя лопатка','ADJACENT_PROFILE')]:
        # Put samples on the sheet layer to keep geometry-selection layers clean.
        x += middle
        sample=line(model,(x,263.8),(x+8,263.8),'SHEET')
        if layer=='PROFILE':
            sample.dxf.color=7
        else:
            sample.rgb=COLORS[layer]
        if layer=='CHORD_RAY':
            sample.dxf.linetype='DASHED'; sample.dxf.ltscale=.12
        text(model,x+10,262.9,label,2.05)
    for center in centers:
        for y in (258,145,32):
            line(model,(center-68,y),(center+68,y),'SHEET')
    text(model,middle+10,22,'δ1 = α1,   δ2 = β2    —    действительный выход потока. Для РК2 углы потока заданы в относительном движении.',2.35)
    text(model,middle+10,14,'χ — угол между хордой и входным потоком. Δ — разность углов потока и металла на выходе.',2.15)
    for center in centers:
        text(model,center-150,-30,'Вход РК2 (1) и выход РК2 (2)     ·     1 мм = 1 м/с',5.)

    checks=[]
    wang=measured.loc[measured['Метод']=='Wang'].set_index(['Венец','Сечение'])
    for index,(group,p) in enumerate(zip(groups,sections,strict=True)):
        if (p['row'],p['section']) != (('СА2','РК2')[index//3],2*(index%3)):
            raise ValueError('Нарушена последовательность сечений СА2 и РК2')
        result=wang.loc[(p['row'],('Втулка','Среднее','Периферия')[index%3])]
        checks += geometry(model,group,p,result['Угол по горлу, °'],index,centers[index%3])
    triangle_checks=draw_triangles(model,velocity_sections,centers)

    # The paper view and the model have the same physical size.
    height=297-bottom
    layout=doc.layout()
    layout.page_setup(size=(width,height),margins=(0,0,0,0),units='mm',scale=(1,1))
    doc.layers.new('VIEWPORTS',dxfattribs={'plot':0})
    layout.add_viewport(center=(width/2,height/2),size=(width-10,height-10),
                        view_center_point=(width/2,(297+bottom)/2),
                        view_height=height-10,status=2,dxfattribs={'layer':'VIEWPORTS'})
    zoom.extents(model,factor=1.05)
    destination=Path(destination)
    doc.saveas(destination)
    check=ezdxf.readfile(destination)
    audit=check.audit()
    assert check.units==4 and not audit.errors and not audit.fixes
    for handle,note,value in checks:
        if handle is not None:
            arc=check.entitydb[handle].dxf
            np.testing.assert_allclose((arc.end_angle-arc.start_angle)%360,abs(value),atol=1.e-7,rtol=0)
        assert check.entitydb[note].dxf.text == formatted(value)+'°'
    assert len(check.modelspace().query('SPLINE[layer=="PROFILE"]'))==18
    assert len(check.modelspace().query('LWPOLYLINE[layer=="CAMBER"]'))==6
    neighbors = check.modelspace().query('*[layer=="ADJACENT_PROFILE"]')
    assert Counter(e.dxftype() for e in neighbors) == {'SPLINE':18, 'ARC':24}
    pitch_dims = check.modelspace().query('DIMENSION[layer=="PITCH_DIM"]')
    np.testing.assert_allclose([d.get_measurement() for d in pitch_dims],
                               [p['pitch_mm'] for p in sections], atol=1.e-8, rtol=0)
    for dimension, p in zip(pitch_dims, sections, strict=True):
        labels = [e.dxf.text for e in dimension.virtual_entities() if e.dxftype()=='MTEXT']
        assert labels == ['t = '+formatted(p['pitch_mm'])]
    for handles, vertices, arcs in triangle_checks:
        c,w,u = [check.entitydb[h].dxf for h in handles]
        vectors = np.array([np.array(e.end-e.start)[:2] for e in (c,w,u)])
        np.testing.assert_allclose(vectors,[vertices[1],vertices[2],vertices[1]-vertices[2]],
                                   atol=1.e-8,rtol=0)
        assert c.start.isclose(w.start) and u.start.isclose(w.end) and u.end.isclose(c.end)
        for handle,value in arcs:
            if handle is not None:
                arc=check.entitydb[handle].dxf
                np.testing.assert_allclose((arc.end_angle-arc.start_angle)%360,value,atol=1.e-7,rtol=0)
    preview(check,destination.with_suffix('.png'),width,bottom)
    return destination
