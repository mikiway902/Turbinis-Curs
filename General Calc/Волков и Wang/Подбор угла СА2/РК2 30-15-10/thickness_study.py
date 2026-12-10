"""Planar RK2 thickness trial. The area ratio is measured after all profiles are built."""
from dataclasses import dataclass
from pathlib import Path

import ezdxf
from ezdxf import zoom
from ezdxf.enums import TextEntityAlignment
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize_scalar
from shapely import maximum_inscribed_circle
from shapely.affinity import translate
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import nearest_points

import profiles as planar

NAMES = ('Втулка', 'Среднее', 'Периферия')


@dataclass
class RationalCubic:
    points: np.ndarray
    weight: float  # Volkov trapezoid with weights (1, w, w, 1).

    def trace(self, t):
        s = 1-t
        basis = np.stack([s**3, 3*s**2*t*self.weight, 3*s*t**2*self.weight, t**3], axis=1)
        return basis @ self.points / basis.sum(axis=1)[:, None]

    def reverse(self):
        return RationalCubic(self.points[::-1], self.weight)


def volkov(p, j):
    if j == 2:
        return planar.section('Волков',p)
    a,d,b,e,h,ts,tp,us,up,th,rear,front = planar.reference_geometry(p)
    # Fitted pressure-side contact and tangent of the maximum inscribed circle,
    # and inner weights for three suction segments and two pressure segments.
    # The fit keeps the disk inside the contour and the prescribed throat open.
    lower,angle,weights = (
        ([2.13854575,-.31867533], -14.42242012, [1.34887296,2.2836387,1.,1.,1.2775152])
        if j == 0 else ([2.6,0.], -10.5, [1.]*5))
    lower = np.array(lower)
    tangent = planar.tangent(angle)
    upper = lower + p['max_thickness_mm']*planar.normal(tangent)
    spans = [(a,upper,ts,tangent), (upper,h,tangent,th), (h,b,th,us),
             (d,lower,tp,tangent), (lower,e,tangent,up)]
    curves = [RationalCubic(planar.controls(*span,(2/3,2/3)), w) for span,w in zip(spans,weights,strict=True)]
    return curves[:3]+rear+[c.reverse() for c in curves[3:][::-1]]+front


def wang(p, j):
    if j != 0:
        return planar.section('Wang',p)
    a,d,b,e,h,ts,tp,us,up,th,rear,front = planar.reference_geometry(p)
    # Independently adjusted cubic handles allow for the much thicker root.
    # All five contact positions and tangents are fixed. The rear suction
    # quartic matches the curvature of the front cubic at the throat.
    suction = planar.controls(a,h,ts,th,(.98140543,.81919321))
    v = 3*(suction[-1]-suction[-2])
    w = 6*(suction[-1]-2*suction[-2]+suction[-3])
    tail = planar.quartic_tail(h,b,th,us,planar.cross(v,w)/np.linalg.norm(v)**3)

    def curves(f):
        pressure = planar.Curve(planar.controls(d,e,tp,up,(f,.61866017)))
        return [planar.Curve(suction),tail,*rear,pressure.reverse(),*front]

    def error(f):
        poly = Polygon(planar.trace(curves(f),420))
        return 2*maximum_inscribed_circle(poly,tolerance=1e-5).length-p['max_thickness_mm']

    # First keep the previous root's three handles and vary the fourth within
    # its endpoint tangent triangle. A slimmer section can require both sides
    # to move; in that case use the same Wang fit as in the other sections.
    lo, hi = .02, .98
    if error(lo)*error(hi) > 0:
        return planar.section('Wang', p)
    handle = brentq(error,lo,hi,xtol=1.e-8)
    return curves(handle)


def local_diameter(poly, le, chord, fraction):
    normal = planar.normal(planar.unit(chord))
    center = le+fraction*chord
    cut = poly.intersection(LineString([center-60*normal,center+60*normal]))
    if cut.geom_type != 'LineString' or cut.is_empty:
        raise ValueError('Неоднозначное сечение на нормали к хорде')
    best = minimize_scalar(lambda t:-poly.boundary.distance(cut.interpolate(t,normalized=True)),
                           bounds=(0,1),method='bounded',options={'xatol':1.e-9})
    return -2*best.fun


def measures(p, curves, n=1000):
    le = np.array(p['le'])
    chord = np.array(p['te'])-le
    poly = Polygon(planar.trace(curves,n))
    neighbor = translate(poly,yoff=p['pitch_mm'])
    if not poly.is_valid or poly.intersects(neighbor):
        raise ValueError('Самопересечение или перекрытие соседних профилей')
    disk = maximum_inscribed_circle(poly,tolerance=.00001)
    dmax = 2*disk.length
    first, second = nearest_points(poly,neighbor)
    ends = np.array([first.coords[0],second.coords[0]])
    gap = np.linalg.norm(ends[1]-ends[0])
    x = ends[:,0].mean()
    height_factor = (p['height_in']+(p['height_out']-p['height_in'])*x/p['bax_model_mm'])/p['height_out']
    gap_angle = np.degrees(np.arcsin(gap/p['pitch_mm']))*height_factor
    ref = planar.reference_geometry(p)
    # Confirm the reference contact is a global minimum, not a narrower
    # passage at a different chordwise station.
    if np.linalg.norm(ends[0]-ref[4]) > .025:
        raise ValueError('Минимальный просвет сместился из расчётного горла')
    np.testing.assert_allclose([dmax,gap], [p['max_thickness_mm'],p['throat_mm']],rtol=0,atol=.001)
    if abs(gap_angle-p['out_flow']) > 2.:
        raise ValueError('Угол по горлу вышел за проектный допуск 2°')
    ps_front = curves[-3].points
    ps_back = curves[5 if len(curves)==9 else 4].points
    in_dir,out_dir = ps_front[-2]-ps_front[-1], ps_back[0]-ps_back[1]
    measured_angles = [90-np.degrees(np.arctan2(in_dir[1],in_dir[0])),
                       90+np.degrees(np.arctan2(out_dir[1],out_dir[0]))]
    np.testing.assert_allclose(measured_angles,[p['in_metal'],p['out_metal']],atol=1.e-8,rtol=0)
    return dict(polygon=poly,center=np.array(disk.coords[0]),diameter=dmax,area=poly.area,
                gap_end=ends,gap=gap,angle=gap_angle,length=np.linalg.norm(chord),
                local=[local_diameter(poly,le,chord,f) for f in (.25,.5,.75)])


def plane(p, xy):
    local = np.asarray(xy)-p['le']
    sign = 1 if p['row']=='СА2' else -1
    return local[...,::-1] * [sign, -1]  # same tangential axis for both rows; flow downwards


def camber_line(curves, polygon, le, te):
    """Equidistant branch between the circular edge centres, extended to the chord ends."""
    rear = next(i for i, curve in enumerate(curves) if isinstance(curve, planar.Arc))
    # Split the outline at the two chord ends, including each side of both round edges.
    suction_curves = [curves[-1], *curves[:rear+1]]
    pressure_curves = curves[rear+1:-1]
    samples = np.linspace(0, 1, 1001)
    suction, pressure = [
        LineString(np.vstack([curve.trace(samples) for curve in side]))
        for side in (suction_curves, pressure_curves)
    ]
    front_center, rear_center = curves[-1].center, curves[rear].center
    ymin, ymax = polygon.bounds[1::2]

    def distance_difference(point):
        return suction.distance(point) - pressure.distance(point)

    def center_at(x):
        cut = polygon.intersection(LineString([(x, ymin-1), (x, ymax+1)]))
        if cut.geom_type != 'LineString' or cut.is_empty:
            raise ValueError('Неоднозначное поперечное сечение для средней линии')
        low, high = cut.bounds[1::2]
        y = brentq(lambda y: distance_difference(Point(x, y)), low, high, xtol=1.e-10)
        return np.array([x, y])

    # Resolve bends where the closest contact changes from one flank segment to another.
    fractions = (1 - np.cos(np.linspace(0, np.pi, 201))) / 2
    stations = front_center[0] + fractions[1:-1] * (rear_center[0] - front_center[0])
    points = [front_center, *(center_at(x) for x in stations), rear_center]
    for _ in range(10):
        refined = [points[0]]
        for start, end in zip(points, points[1:]):
            midpoint = (start + end)/2
            if abs(distance_difference(Point(midpoint))) > .00025:
                refined.append(center_at(midpoint[0]))
            refined.append(end)
        if len(refined) == len(points):
            break
        points = refined
    points = np.array([le, *points, te])
    line = LineString(points)
    if not line.is_simple or not polygon.buffer(1.e-8).covers(line):
        raise ValueError('Средняя линия выходит за контур или пересекает себя')
    for fraction in (.25, .5, .75):
        interiors = points[:-1] + fraction*np.diff(points, axis=0)
        if max(abs(distance_difference(Point(xy))) for xy in interiors) > .001:
            raise ValueError('Погрешность равноудалённости средней линии превышает 0,001 мм')
    return points


def write_cad(path, sections):
    doc=ezdxf.new('R2010',setup=True,units=4)
    for name,color,weight in [('PROFILE',7,35),('CHORD',8,13),('THROAT',4,18),
                              ('ADJACENT_TE',8,13),('D_MAX',3,13),('TEXT',7,18)]:
        doc.layers.new(name,dxfattribs={'color':color,'lineweight':weight})
    has_camber = 'camber' in sections[0][2]
    if has_camber:
        doc.layers.new('CAMBER', dxfattribs={'color': 6, 'lineweight': 18})
    doc.styles.new('SectionText',dxfattribs={'font':'Arial.ttf'})
    ms=doc.modelspace()
    def note(x,y,string,height):
        obj=ms.add_text(string,dxfattribs={'height':height,'style':'SectionText','layer':'TEXT'})
        obj.set_placement((x,y),align=TextEntityAlignment.CENTER)
    rows = list(dict.fromkeys(p['row'] for p, _, _ in sections))
    method = path.stem.split(' — ')[-1]
    for row_index, row in enumerate(rows):
        note(36, 28-35*row_index, f'{row}   ·   {method}   ·   размеры в мм', 1.8)

    def placement(p):
        column = p['section']//2
        x = 33*column + (13 if p['row']=='СА2' else 2)
        return np.array([x, 18.-35*rows.index(p['row'])])

    sample=np.linspace(0,1,65)
    for p,curves,m in sections:
        j = p['section']//2
        origin = placement(p)
        xf=lambda xy:origin+plane(p,xy)
        center_x = 33*j+6
        dy = origin[1]-18
        note(center_x,22+dy,NAMES[j],1.3)
        ms.add_line(xf(p['le']),xf(p['te']),dxfattribs={'layer':'CHORD','linetype':'DASHED','ltscale':.1})
        if has_camber:
            ms.add_lwpolyline(xf(m['camber']), dxfattribs={'layer': 'CAMBER'})
        for i,c in enumerate(curves):
            attrs={'layer':'PROFILE'}
            if isinstance(c,planar.Arc):
                center=xf(c.center)
                v=xf(c.trace(np.array([0.,1.])))-center
                angles=np.degrees(np.arctan2(v[:,1],v[:,0]))
                sign = 1 if p['row']=='СА2' else -1
                if sign*(c.end-c.start)<0: angles=angles[::-1]
                ms.add_arc(center,c.radius,*angles,dxfattribs=attrs)
                if i in (len(curves)//2-1,len(curves)//2):
                    ms.add_arc(xf(c.center+[0,p['pitch_mm']]),c.radius,*angles,dxfattribs={'layer':'ADJACENT_TE'})
            else:
                pts=xf(c.points); xyz=np.column_stack([pts,np.zeros(len(pts))])
                if isinstance(c,RationalCubic) and c.weight!=1.:
                    ms.add_rational_spline(xyz,[1.,c.weight,c.weight,1.],degree=3,dxfattribs=attrs)
                else:
                    ms.add_open_spline(xyz,degree=len(xyz)-1,dxfattribs=attrs)
        ms.add_circle(xf(m['center']),m['diameter']/2,dxfattribs={'layer':'D_MAX'})
        ms.add_line(*xf(m['gap_end']),dxfattribs={'layer':'THROAT'})
        inlet, outlet = ('α0л', 'α1л') if p['row']=='СА2' else ('β1л', 'β2л')
        note(center_x,1.0+dy,f"Dmax = {m['diameter']:.3f} мм    F = {m['area']:.3f} мм²",.94)
        note(center_x,-.8+dy,f"Горло = {m['gap']:.3f} мм    {inlet} = {p['in_metal']:.3f}°    {outlet} = {p['out_metal']:.3f}°",.75)
    zoom.extents(ms,factor=1.1); doc.saveas(path)
    reread=ezdxf.readfile(path)
    audit=reread.audit()
    assert reread.units==4 and not audit.errors and not audit.fixes
    entities=list(reread.modelspace().query('*[layer=="PROFILE"]'))
    k=0
    for p,curves,m in sections:
        origin=placement(p)
        for c in curves:
            entity=entities[k]; k+=1
            if isinstance(c,planar.Arc):
                assert entity.dxftype()=='ARC'
                got=np.array(list(entity.vertices(entity.angles(len(sample)))))[:,:2]
            else:
                assert entity.dxftype()=='SPLINE'
                got=np.array(list(entity.construction_tool().points(sample)))[:,:2]
            expected=origin+plane(p,c.trace(sample))
            if np.linalg.norm(got[-1]-expected[0])<np.linalg.norm(got[0]-expected[0]):
                got=got[::-1]
            np.testing.assert_allclose(got,expected,rtol=0,atol=1.e-7)
    assert k==len(entities)
    if has_camber:
        lines = reread.modelspace().query('LWPOLYLINE[layer=="CAMBER"]')
        for entity, (p, _, m) in zip(lines, sections, strict=True):
            expected = placement(p) + plane(p, m['camber'])
            np.testing.assert_allclose(entity.get_points('xy'), expected, atol=1.e-8, rtol=0)


def draw(all_sections, path):
    first_sections = next(iter(all_sections.values()))
    rows = list(dict.fromkeys(p['row'] for p, _, _ in first_sections))
    combined = len(rows)>1
    panels = [(row, method, [s for s in sections if s[0]['row']==row])
              for row in rows for method, sections in all_sections.items()]
    fig,axes = plt.subplots(len(panels),3,figsize=(11.2,11.8 if combined else 6.8))
    has_camber = 'camber' in first_sections[0][2]
    camber_color = '#96205f'
    for i,(row,method,sections) in enumerate(panels):
        for j,(p,curves,m) in enumerate(sections):
            ax=axes[i,j]
            xy=plane(p,np.array(m['polygon'].exterior.coords))
            ax.fill(*xy.T,facecolor='#e4efed',edgecolor='#1a3e41',lw=1.7)
            ax.plot(*plane(p,[p['le'],p['te']]).T,color='#688086',ls='--',lw=.8)
            ax.add_patch(Circle(plane(p,m['center']),m['diameter']/2,fill=False,color='#a4521e',lw=1.1))
            for arc in planar.reference_geometry(p)[-2]:
                near=arc.trace(np.linspace(0,1,70))+[0,p['pitch_mm']]
                ax.plot(*plane(p,near).T,color='#87929a',lw=1.0)
            ax.plot(*plane(p,m['gap_end']).T,color='#39769b',lw=1.1,marker='o',ms=2.2)
            if has_camber:
                ax.plot(*plane(p,m['camber']).T, color=camber_color, lw=1.45)
            ax.set(xlim=(-16,4.9) if row=='СА2' else (-6.9,14),ylim=(-14.6,2.1),aspect='equal')
            ax.axis('off')
            if i==0:
                relative_thickness = p['max_thickness_mm']/m['length']
                heading = NAMES[j] if combined else f'{NAMES[j]}  ·  {relative_thickness:.0%}'.replace('%',' %')
                ax.set_title(heading,fontsize=13,weight='semibold',pad=8)
            s=f"Толщина {m['diameter']:.2f} мм   ·   Площадь {m['area']:.2f} мм²"
            ax.text(.5,-.05,s.replace('.',','),transform=ax.transAxes,ha='center',fontsize=9.4)
            if j==0:
                ax.text(-.09,.53,f'{row}  ·  {method}' if combined else method,transform=ax.transAxes,
                        rotation=90,ha='center',va='center',fontsize=13,weight='semibold')
    title = 'РК2. Средние линии профилей' if has_camber else 'РК2. Профили при заданной толщине по высоте'
    if combined:
        title = 'СА2 и РК2. Профили второй ступени'
    fig.suptitle(title,fontsize=16,y=.993)
    handles=[Line2D([],[],color='#688086',ls='--',lw=1),Line2D([],[],color='#a4521e',lw=1.3),
             Line2D([],[],color='#39769b',marker='o',ms=3,lw=1)]
    labels = ['Хорда','Окружность максимальной толщины','Горло до кромки соседней лопатки']
    if has_camber:
        handles.insert(0, Line2D([], [], color=camber_color, lw=1.45))
        labels.insert(0, 'Средняя линия')
    fig.legend(handles,labels,loc='lower center',ncols=len(labels),frameon=False,
               bbox_to_anchor=(.5,.008),fontsize=9.5)
    fig.subplots_adjust(left=.085,right=.985,top=.929 if combined else .886,
                        bottom=.061 if combined else .097,hspace=.22,wspace=.10)
    fig.savefig(path,dpi=180,facecolor='white');plt.close(fig)


def section_contours(method, rotor_inputs, hub_fraction, stator_inputs):
    if stator_inputs is not None:
        for index, p in zip((0,2,4), stator_inputs, strict=True):
            assert (p['row'],p['section']) == ('СА2',index)
            yield p, planar.section(method, p)

    make = volkov if method=='Волков' else wang
    for j,(source,fraction) in enumerate(zip(rotor_inputs,(hub_fraction,.15,.10),strict=True)):
        assert (source['row'],source['section']) == ('РК2',2*j)
        thickness = fraction*np.linalg.norm(np.subtract(source['te'],source['le']))
        p = dict(source,max_thickness_mm=thickness,r_le_mm=thickness*.25)
        yield p, make(p,j)


def run(records, destination, *, hub_fraction=0.30, include_camber=False, stator_records=None):
    destination=Path(destination)
    destination.mkdir(exist_ok=True,parents=True)
    by_method={}; table=[]
    combined = stator_records is not None
    drawing_name = 'СА2 и РК2' if combined else 'РК2'
    for method in planar.METHODS:
        sections=[]
        for p,curves in section_contours(method,records,hub_fraction,stator_records):
            m=measures(p,curves)
            coarse=measures(p,curves,500)
            np.testing.assert_allclose([m['area'],m['gap'],m['diameter']],
                                       [coarse['area'],coarse['gap'],coarse['diameter']],atol=.0005,rtol=0)
            if include_camber:
                m['camber'] = camber_line(curves, m['polygon'], p['le'], p['te'])
            sections.append((p,curves,m))
            data = {'Метод':method}
            if combined:
                data['Венец'] = p['row']
            data.update({'Сечение':NAMES[p['section']//2],'Хорда, мм':m['length'],
                'Задано, %':100*p['max_thickness_mm']/m['length'],'Измерено, %':100*m['diameter']/m['length'],
                'Макс. толщина, мм':m['diameter'],'Площадь, мм²':m['area'],
                'Горло заданное, мм':p['throat_mm'],'Горло фактическое, мм':m['gap'],
                'Угол по горлу, °':m['angle'],
                ('Угол выхода потока, °' if combined else 'β₂ потока, °'):p['out_flow'],
                'Ошибка угла горла, °':m['angle']-p['out_flow'],
                ('Лопаточный угол входа, °' if combined else 'β₁л, °'):p['in_metal'],
                ('Лопаточный угол выхода, °' if combined else 'β₂л, °'):p['out_metal'],
                'Радиус входной кромки, мм':p['r_le_mm'],'Радиус выходной кромки, мм':p['r_te_mm'],
                **{f'Толщина при {s}% хорды, мм':value for s,value in zip((25,50,75),m['local'])}})
            if combined:
                chord = np.subtract(p['te'],p['le'])
                data['Центр окружности, % хорды'] = 100*((m['center']-p['le']) @ chord)/(chord @ chord)
            table.append(data)
        by_method[method]=sections
    results=pd.DataFrame(table)
    group=['Метод','Венец'] if combined else ['Метод']
    areas=results.pivot(index=group,columns='Сечение',values='Площадь, мм²')
    ratios=(areas['Втулка']/areas['Периферия']).rename('Fвт / Fпер')
    for method,sections in by_method.items():
        write_cad(destination/f'{drawing_name} — {method}.dxf',sections)
    results=results.join(ratios,on=group)
    results.to_csv(destination/f'Параметры {drawing_name}.csv',index=False,encoding='utf-8-sig')
    draw(by_method,destination/f'{drawing_name} — три сечения.png')
    return results,ratios
