# -*- coding: utf-8 -*-
"""
Stage 3: 分割Mask → IFC BIM 自动生成
从语义分割结果提取建筑构件几何，生成IFC 2x3文件

输入: segmentation mask (numpy array, H×W, values 0-3)
输出: IFC文件

类别: 0=Background, 1=Wall, 2=Window, 3=Door
"""
import numpy as np
from pathlib import Path
import uuid
import datetime
import json

# ============================================================
# 几何提取
# ============================================================

def extract_wall_segments(mask, min_area=100):
    """Exact disjoint rectangles. Filter noise before splitting a connected wall."""
    from scipy import ndimage
    labels, _ = ndimage.label(mask == 1)
    valid = np.bincount(labels.ravel()) >= min_area
    valid[0] = False
    pixels = np.pad(valid[labels], ((0, 1), (1, 1)))
    active, walls = {}, []
    for y, row in enumerate(pixels):
        spans = np.flatnonzero(row[1:] != row[:-1]).reshape(-1, 2)
        current = {(int(a), int(b)): active.get((a, b), y) for a, b in spans}
        for (a, b), top in active.items():
            if (a, b) in current:
                continue
            w, h = b-a, y-top
            walls.append(dict(id=len(walls)+1, bbox=(a, top, b-1, y-1),
                              center=((a+b)/2, (top+y)/2), length=max(w, h),
                              thickness=min(w, h), area_px=w*h,
                              orientation="horizontal" if w >= h else "vertical"))
        active = current
    return walls


def extract_openings(mask, class_id, walls, max_dist=30):
    """Four-connected spans measured on pixel edges, not closed contour lengths."""
    from scipy import ndimage
    labels, _ = ndimage.label(mask == class_id)
    sizes = np.bincount(labels.ravel())
    openings = []
    for i, (rows, cols) in enumerate(ndimage.find_objects(labels), start=1):
        if sizes[i] < 20:
            continue
        x, y, u, v = cols.start, rows.start, cols.stop, rows.stop
        w, h = u-x, v-y
        host, best = None, max_dist**2
        for wall in walls:
            a, b, c, d = wall["bbox"]
            dist = max(0, a-u, x-c-1)**2 + max(0, b-v, y-d-1)**2
            if dist < best:
                host, best = wall["id"], dist
        openings.append(dict(id=i, type="window" if class_id == 2 else "door",
                             bbox=(x, y, u-1, v-1), center=((x+u)/2, (y+v)/2),
                             width=max(w, h), height=min(w, h), vertical=h > w,
                             host_wall_id=host))
    return openings


def compute_geometry(mask, scale=1.0):
    """从mask提取矢量化几何"""
    walls = extract_wall_segments(mask)
    groups = {"walls": walls, "windows": extract_openings(mask, 2, walls),
              "doors": extract_openings(mask, 3, walls)}
    result = {}
    for name, items in groups.items():
        result[name] = []
        for item in items:
            x, y, xmax, ymax = item["bbox"]
            x, y, u, v = (float(d)*scale for d in (x, y, xmax+1, ymax+1))
            entry = dict(id=item["id"], pts=[[x,y],[u,y],[u,v],[x,v]],
                         area=(u-x)*(v-y), bbox=[x,y,u-x,v-y])
            if name != "walls":
                entry["width"] = item["width"] * scale
            result[name].append(entry)
    return result


def resolve_doors(mask, walls, door_state=None):
    """Explicit component ID -> door, passage or unknown. Omission keeps v1.0 semantics."""
    candidates = extract_openings(mask, 3, walls)
    if door_state is None:
        return candidates, [], []
    valid_ids = {d["id"] for d in candidates}
    if set(door_state) - valid_ids or set(door_state.values()) - {"door", "passage", "unknown"}:
        raise ValueError("Invalid opening ID or state")
    doors, passages, pending = [], [], []
    for op in candidates:
        state = door_state.get(op["id"], "unknown")
        if state == "door":
            doors.append(op)
        else:
            (passages if state == "passage" else pending).append(op["id"])
    return doors, passages, pending


def extract_rooms(mask, min_area=500):
    """Ignore every exterior component connected to an image edge."""
    from scipy import ndimage
    labels, _ = ndimage.label(mask == 0)
    edge = set(np.r_[labels[0], labels[-1], labels[:, 0], labels[:, -1]])
    sizes = np.bincount(labels.ravel())
    rooms = []
    for i, (rows, cols) in enumerate(ndimage.find_objects(labels), start=1):
        if i in edge or sizes[i] < min_area:
            continue
        x, y, u, v = cols.start, rows.start, cols.stop, rows.stop
        rooms.append(dict(id=len(rooms)+1, bbox=(x, y, u-1, v-1),
                          center=((x+u)/2, (y+v)/2), area_px=int(sizes[i]),
                          width=u-x, height=v-y))
    return rooms


# ============================================================
# IFC 生成（纯STEP文件模板，不依赖ifcopenshell）
# ============================================================

def _guid():
    chars = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz_$"
    value = uuid.uuid4().int
    return "".join(chars[(value >> shift) & 63] for shift in range(126, -1, -6))


def generate_ifc(walls, windows, doors, rooms, 
                 scale=0.01, floor_height=3.0, wall_height=2.8,
                 output_path='output.ifc'):
    """
    生成IFC 2x3 STEP文件
    
    Args:
        walls: extract_wall_segments() 返回
        windows: extract_openings(mask, 2) 返回
        doors: extract_openings(mask, 3) 返回
        rooms: extract_rooms() 返回
        scale: 像素到米的换算（默认1px=0.01m=1cm）
        floor_height: 层高(m)
        wall_height: 墙高(m)
        output_path: 输出IFC文件路径
    """
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("scale must be finite and positive")
    now = datetime.datetime.now().strftime('%Y-%m-%dT%H:%M:%S')
    
    lines = []
    entity_id = [0]  # mutable counter
    
    def next_id():
        entity_id[0] += 1
        return entity_id[0]
    
    def add(line):
        lines.append(line)
        return entity_id[0]
    
    # === HEADER ===
    lines.append("ISO-10303-21;")
    lines.append("HEADER;")
    lines.append(f"FILE_DESCRIPTION(('ViewDefinition [CoordinationView]'),'2;1');")
    lines.append(f"FILE_NAME('{Path(output_path).name}','{now}',('AutoBIM Pipeline'),(''),'',' ','');")
    lines.append("FILE_SCHEMA(('IFC2X3'));")
    lines.append("ENDSEC;")
    lines.append("DATA;")
    
    # === 基础实体 ===
    # Person/Org/App
    pid = next_id(); add(f"#{pid}=IFCPERSON($,$,'',$,$,$,$,$);")
    oid = next_id(); add(f"#{oid}=IFCORGANIZATION($,'AutoBIM',$,$,$);")
    poid = next_id(); add(f"#{poid}=IFCPERSONANDORGANIZATION(#{pid},#{oid},$);")
    appid = next_id(); add(f"#{appid}=IFCAPPLICATION(#{oid},'1.0','FloorPlan2BIM','FP2BIM');")
    ownerid = next_id(); add(f"#{ownerid}=IFCOWNERHISTORY(#{poid},#{appid},$,.ADDED.,$,$,$,0);")
    
    # Units
    uid1 = next_id(); add(f"#{uid1}=IFCSIUNIT(*,.LENGTHUNIT.,$,.METRE.);")
    uid2 = next_id(); add(f"#{uid2}=IFCSIUNIT(*,.AREAUNIT.,$,.SQUARE_METRE.);")
    uid3 = next_id(); add(f"#{uid3}=IFCSIUNIT(*,.VOLUMEUNIT.,$,.CUBIC_METRE.);")
    uid4 = next_id(); add(f"#{uid4}=IFCSIUNIT(*,.PLANEANGLEUNIT.,$,.RADIAN.);")
    unitsid = next_id(); add(f"#{unitsid}=IFCUNITASSIGNMENT((#{uid1},#{uid2},#{uid3},#{uid4}));")
    
    # Geometric context
    orig3d = next_id(); add(f"#{orig3d}=IFCCARTESIANPOINT((0.,0.,0.));")
    dir_z = next_id(); add(f"#{dir_z}=IFCDIRECTION((0.,0.,1.));")
    dir_x = next_id(); add(f"#{dir_x}=IFCDIRECTION((1.,0.,0.));")
    axis3d = next_id(); add(f"#{axis3d}=IFCAXIS2PLACEMENT3D(#{orig3d},#{dir_z},#{dir_x});")
    ctx = next_id(); add(f"#{ctx}=IFCGEOMETRICREPRESENTATIONCONTEXT($,'Model',3,1.E-5,#{axis3d},$);")
    
    # Project
    projid = next_id(); add(f"#{projid}=IFCPROJECT('{_guid()}',#{ownerid},'AutoBIM Project',$,$,$,$,(#{ctx}),#{unitsid});")
    
    # Site
    site_place = next_id(); add(f"#{site_place}=IFCLOCALPLACEMENT($,#{axis3d});")
    siteid = next_id(); add(f"#{siteid}=IFCSITE('{_guid()}',#{ownerid},'Site',$,$,#{site_place},$,$,.ELEMENT.,$,$,$,$,$);")
    
    # Building
    bld_place = next_id(); add(f"#{bld_place}=IFCLOCALPLACEMENT(#{site_place},#{axis3d});")
    bldid = next_id(); add(f"#{bldid}=IFCBUILDING('{_guid()}',#{ownerid},'Building',$,$,#{bld_place},$,$,.ELEMENT.,$,$,$);")
    
    # Storey
    sty_place = next_id(); add(f"#{sty_place}=IFCLOCALPLACEMENT(#{bld_place},#{axis3d});")
    styid = next_id(); add(f"#{styid}=IFCBUILDINGSTOREY('{_guid()}',#{ownerid},'Ground Floor',$,$,#{sty_place},$,$,.ELEMENT.,0.);")
    
    # Spatial hierarchy
    rel1 = next_id(); add(f"#{rel1}=IFCRELAGGREGATES('{_guid()}',#{ownerid},$,$,#{projid},(#{siteid}));")
    rel2 = next_id(); add(f"#{rel2}=IFCRELAGGREGATES('{_guid()}',#{ownerid},$,$,#{siteid},(#{bldid}));")
    rel3 = next_id(); add(f"#{rel3}=IFCRELAGGREGATES('{_guid()}',#{ownerid},$,$,#{bldid},(#{styid}));")
    
    # === 墙体 ===
    wall_ids = []
    for w in walls:
        cx_m = w['center'][0] * scale
        cy_m = w['center'][1] * scale
        length_m = w['length'] * scale
        thick_m = w['thickness'] * scale
        
        # 墙体位置
        wp = next_id(); add(f"#{wp}=IFCCARTESIANPOINT(({cx_m:.4f},{cy_m:.4f},0.));")
        
        if w['orientation'] == 'horizontal':
            wd = next_id(); add(f"#{wd}=IFCDIRECTION((1.,0.,0.));")
        else:
            wd = next_id(); add(f"#{wd}=IFCDIRECTION((0.,1.,0.));")
        
        wa2d = next_id(); add(f"#{wa2d}=IFCAXIS2PLACEMENT3D(#{wp},#{dir_z},#{wd});")
        wlp = next_id(); add(f"#{wlp}=IFCLOCALPLACEMENT(#{sty_place},#{wa2d});")
        
        # 挤出体（矩形截面 × 墙高）
        rp1 = next_id(); add(f"#{rp1}=IFCCARTESIANPOINT(({-length_m/2:.4f},{-thick_m/2:.4f}));")
        rp2 = next_id(); add(f"#{rp2}=IFCCARTESIANPOINT(({length_m/2:.4f},{-thick_m/2:.4f}));")
        rp3 = next_id(); add(f"#{rp3}=IFCCARTESIANPOINT(({length_m/2:.4f},{thick_m/2:.4f}));")
        rp4 = next_id(); add(f"#{rp4}=IFCCARTESIANPOINT(({-length_m/2:.4f},{thick_m/2:.4f}));")
        poly = next_id(); add(f"#{poly}=IFCPOLYLINE((#{rp1},#{rp2},#{rp3},#{rp4},#{rp1}));")
        profile = next_id(); add(f"#{profile}=IFCARBITRARYCLOSEDPROFILEDEF(.AREA.,$,#{poly});")
        
        ext_dir = next_id(); add(f"#{ext_dir}=IFCDIRECTION((0.,0.,1.));")
        ext = next_id(); add(f"#{ext}=IFCEXTRUDEDAREASOLID(#{profile},#{axis3d},#{ext_dir},{wall_height:.2f});")
        
        shape_rep = next_id(); add(f"#{shape_rep}=IFCSHAPEREPRESENTATION(#{ctx},'Body','SweptSolid',(#{ext}));")
        prod_shape = next_id(); add(f"#{prod_shape}=IFCPRODUCTDEFINITIONSHAPE($,$,(#{shape_rep}));")
        
        wid = next_id()
        add(f"#{wid}=IFCWALL('{_guid()}',#{ownerid},'Wall_{w['id']}',$,$,#{wlp},#{prod_shape},$);")
        wall_ids.append(wid)
    
    # === 门窗 ===
    opening_ids = []
    for op in windows + doors:
        width_m = op['width'] * scale
        op_h = op['height'] * scale
        cx_m = op['center'][0] * scale
        cy_m = op['center'][1] * scale
        
        sill_h = 0.9 if op["type"] == "window" else 0.0
        op_height = 1.5 if op["type"] == "window" else 2.1
        op_p = next_id(); add(f"#{op_p}=IFCCARTESIANPOINT(({cx_m:.4f},{cy_m:.4f},{sill_h:.4f}));")
        axis = dir_x
        if op.get("vertical"):
            axis = next_id(); add(f"#{axis}=IFCDIRECTION((0.,1.,0.));")
        oa2d = next_id(); add(f"#{oa2d}=IFCAXIS2PLACEMENT3D(#{op_p},#{dir_z},#{axis});")
        olp = next_id(); add(f"#{olp}=IFCLOCALPLACEMENT(#{sty_place},#{oa2d});")

        orp1 = next_id(); add(f"#{orp1}=IFCCARTESIANPOINT(({-width_m/2:.4f},{-op_h/2:.4f}));")
        orp2 = next_id(); add(f"#{orp2}=IFCCARTESIANPOINT(({width_m/2:.4f},{-op_h/2:.4f}));")
        orp3 = next_id(); add(f"#{orp3}=IFCCARTESIANPOINT(({width_m/2:.4f},{op_h/2:.4f}));")
        orp4 = next_id(); add(f"#{orp4}=IFCCARTESIANPOINT(({-width_m/2:.4f},{op_h/2:.4f}));")
        opoly = next_id(); add(f"#{opoly}=IFCPOLYLINE((#{orp1},#{orp2},#{orp3},#{orp4},#{orp1}));")
        oprofile = next_id(); add(f"#{oprofile}=IFCARBITRARYCLOSEDPROFILEDEF(.AREA.,$,#{opoly});")
        
        oext_dir = next_id(); add(f"#{oext_dir}=IFCDIRECTION((0.,0.,1.));")
        oext = next_id(); add(f"#{oext}=IFCEXTRUDEDAREASOLID(#{oprofile},#{axis3d},#{oext_dir},{op_height:.2f});")
        oshape = next_id(); add(f"#{oshape}=IFCSHAPEREPRESENTATION(#{ctx},'Body','SweptSolid',(#{oext}));")
        oprod = next_id(); add(f"#{oprod}=IFCPRODUCTDEFINITIONSHAPE($,$,(#{oshape}));")
        
        if op['type'] == 'window':
            eid = next_id()
            add(f"#{eid}=IFCWINDOW('{_guid()}',#{ownerid},'Window_{op['id']}',$,$,#{olp},#{oprod},$,{op_height:.2f},{width_m:.4f});")
        else:
            eid = next_id()
            add(f"#{eid}=IFCDOOR('{_guid()}',#{ownerid},'Door_{op['id']}',$,$,#{olp},#{oprod},$,{op_height:.2f},{width_m:.4f});")
        opening_ids.append(eid)
    
    # === 房间/空间 ===
    space_ids = []
    for r in rooms:
        cx_m = r['center'][0] * scale
        cy_m = r['center'][1] * scale
        rw = r['width'] * scale
        rh = r['height'] * scale
        area_m2 = r['area_px'] * scale * scale
        
        sp = next_id(); add(f"#{sp}=IFCCARTESIANPOINT(({cx_m:.4f},{cy_m:.4f},0.));")
        sa = next_id(); add(f"#{sa}=IFCAXIS2PLACEMENT3D(#{sp},$,$);")
        slp = next_id(); add(f"#{slp}=IFCLOCALPLACEMENT(#{sty_place},#{sa});")
        
        sid = next_id()
        add(f"#{sid}=IFCSPACE('{_guid()}',#{ownerid},'Room_{r['id']}','Area={area_m2:.1f}m2',$,#{slp},$,$,.ELEMENT.,.INTERNAL.,$);")
        space_ids.append(sid)
    
    # 空间包含关系
    all_elements = wall_ids + opening_ids
    if all_elements:
        elem_str = ','.join(f'#{e}' for e in all_elements)
        rel_contain = next_id()
        add(f"#{rel_contain}=IFCRELCONTAINEDINSPATIALSTRUCTURE('{_guid()}',#{ownerid},$,$,({elem_str}),#{styid});")
    
    if space_ids:
        space_str = ','.join(f'#{s}' for s in space_ids)
        rel_spaces = next_id()
        add(f"#{rel_spaces}=IFCRELAGGREGATES('{_guid()}',#{ownerid},$,$,#{styid},({space_str}));")
    
    # === FOOTER ===
    lines.append("ENDSEC;")
    lines.append("END-ISO-10303-21;")
    
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    
    return {
        'n_walls': len(walls),
        'n_windows': len(windows),
        'n_doors': len(doors),
        'n_rooms': len(rooms),
        'output': output_path,
        'n_entities': entity_id[0],
    }


# ============================================================
# 主入口
# ============================================================

def mask_to_ifc(mask, output_path='output.ifc', scale=0.01, 
                floor_height=3.0, wall_height=2.8, *, door_state=None):
    """
    端到端：分割mask → IFC文件
    
    Args:
        mask: np.ndarray (H,W), values 0-3
        output_path: 输出IFC路径
        scale: 像素到米 (默认1px=1cm)
        floor_height: 层高
        wall_height: 墙高
    
    Returns:
        dict 统计信息
    """
    if not isinstance(mask, np.ndarray) or mask.ndim != 2 or not mask.size or not np.isin(mask, [0, 1, 2, 3]).all():
        raise ValueError("Expected a nonempty H x W mask with class IDs 0..3")
    print(f"[Stage 3] Extracting geometry from mask {mask.shape}...")
    
    walls = extract_wall_segments(mask)
    print(f"  Walls: {len(walls)}")
    
    windows = extract_openings(mask, 2, walls)
    print(f"  Windows: {len(windows)}")
    
    doors, passages, pending = resolve_doors(mask, walls, door_state)
    print(f"  Doors: {len(doors)}")
    
    rooms = extract_rooms(mask)
    print(f"  Rooms: {len(rooms)}")
    
    result = generate_ifc(walls, windows, doors, rooms,
                          scale=scale, floor_height=floor_height,
                          wall_height=wall_height, output_path=output_path)
    
    result.update(passage_ids=passages, pending_door_ids=pending,
                  door_source="legacy_class_3" if door_state is None else "explicit")
    print(f"  IFC saved: {output_path} ({result['n_entities']} entities)")
    return result


if __name__ == '__main__':
    # 测试：加载一个已有的预测mask
    import sys
    base = Path(__file__).parent
    
    # 尝试从benchmark结果中加载
    test_mask_path = base / "output_paper" / "test_pred_sample.npy"
    if test_mask_path.exists():
        mask = np.load(str(test_mask_path))
    else:
        # 生成一个简单测试mask
        print("Generating synthetic test mask...")
        mask = np.zeros((512, 512), dtype=np.uint8)
        # 外墙
        mask[50:55, 50:450] = 1   # top
        mask[350:355, 50:450] = 1  # bottom
        mask[50:355, 50:55] = 1    # left
        mask[50:355, 445:450] = 1  # right
        # 内墙
        mask[50:355, 200:205] = 1
        # 窗
        mask[50:55, 100:150] = 2
        mask[50:55, 270:320] = 2
        # 门
        mask[200:230, 200:205] = 3
        mask[350:355, 120:150] = 3
    
    out = base / "output_paper" / "test_output.ifc"
    result = mask_to_ifc(mask, str(out), scale=0.01)
    print(f"\nResult: {json.dumps(result, indent=2)}")
