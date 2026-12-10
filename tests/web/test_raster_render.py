# -*- coding: utf-8 -*-
"""栅格出图接口（DAIR-422）：读窗口 → 拉伸 → 色带/RGB → PNG。

需要 ``osgeo``(GDAL) 才能造夹具与出图的用例用 :func:`_require_gdal` **skip**
（不是失败）：CI 的 ``.venv`` 没有 GDAL，这条路径本来就跑不了。不依赖后端的
错误语义（参数校验 / 503 / 缓存里没有的 id / catalog 里不是栅格）照常跑。
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from gis_cli.datacatalog.store import Catalog, DatasetRecord
from gis_cli.web import raster_render

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _require_gdal():
    try:
        from osgeo import gdal
    except Exception:  # pragma: no cover - CI 的 .venv
        pytest.skip("当前解释器没有 osgeo(GDAL)：跳过需要出图的用例")
    gdal.UseExceptions()
    return gdal


def _write_tif(
    path: Path,
    array: np.ndarray,
    *,
    nodata: float | None = None,
    epsg: int | None = 32610,
    origin: tuple[float, float] = (325796.0, 4596655.0),
    pixel: float = 30.0,
) -> Path:
    """现场写一个 GeoTIFF（不往仓库里塞二进制夹具）。``array`` 2D=单波段、3D=多波段。"""
    gdal = _require_gdal()
    from osgeo import osr

    bands = array[np.newaxis, ...] if array.ndim == 2 else array
    count, height, width = bands.shape
    path.parent.mkdir(parents=True, exist_ok=True)
    ds = gdal.GetDriverByName("GTiff").Create(
        str(path), width, height, count, gdal.GDT_Float32
    )
    ds.SetGeoTransform((origin[0], pixel, 0.0, origin[1], 0.0, -pixel))
    if epsg is not None:
        srs = osr.SpatialReference()
        srs.ImportFromEPSG(epsg)
        ds.SetProjection(srs.ExportToWkt())
    for index in range(count):
        band = ds.GetRasterBand(index + 1)
        if nodata is not None:
            band.SetNoDataValue(nodata)
        band.WriteArray(np.ascontiguousarray(bands[index], dtype=np.float32))
        band.FlushCache()
    ds = None  # 必须显式释放：Windows 上不释放会攥着文件锁
    return path


@pytest.fixture()
def dem_raster(workspace: Path) -> Path:
    """偏态的连续地形（x⁴ 梯度）：三种拉伸会给出三张不同的图。"""
    _require_gdal()
    ramp = (np.arange(64) / 63.0) ** 4
    grid = 1000.0 + 2000.0 * np.tile(ramp, (40, 1))
    return _write_tif(workspace / "input" / "dem.tif", grid, nodata=65535.0)


def _pyproj_bounds(path: Path) -> tuple[float, float, float, float]:
    """用 pyproj 对源四至做 densify=21 转型（warp 的 outputBounds 就是这么来的）。"""
    from osgeo import gdal
    from pyproj import CRS, Transformer

    ds = gdal.Open(str(path))
    try:
        gt = ds.GetGeoTransform()
        width, height = ds.RasterXSize, ds.RasterYSize
        wkt = ds.GetProjection()
    finally:
        ds = None
    xs = [gt[0], gt[0] + gt[1] * width]
    ys = [gt[3], gt[3] + gt[5] * height]
    transformer = Transformer.from_crs(
        CRS.from_user_input(wkt), CRS.from_epsg(4326), always_xy=True
    )
    return transformer.transform_bounds(
        min(xs), min(ys), max(xs), max(ys), densify_pts=21
    )


def _render(client: TestClient, auth, path: Path, **params) -> dict:
    params.setdefault("path", str(path))
    response = client.get("/api/catalog/raster/image", params=params, headers=auth)
    assert response.status_code == 200, response.text
    return response.json()


def _png(client: TestClient, auth, url: str) -> bytes:
    response = client.get(url, headers=auth)
    assert response.status_code == 200, response.text
    assert response.headers["content-type"] == "image/png"
    assert response.content[:8] == PNG_MAGIC
    return response.content


def _rgba(data: bytes) -> np.ndarray:
    from PIL import Image

    return np.array(Image.open(io.BytesIO(data)))


# ------------------------------------------------------------------ 正常出图
def test_raster_image_metadata_png_and_cache(
    client: TestClient, auth: dict[str, str], dem_raster: Path
):
    body = _render(client, auth, dem_raster, size=64)
    assert body["cached"] is False
    assert (body["width"], body["height"]) == (64, 40)
    assert body["source_size"] == [64, 40]
    assert body["bands"] == [1]
    assert body["band_count"] == 1
    assert body["stretch"] == "minmax"
    assert body["ramp"] == "gray"
    assert body["png_url"].startswith("/api/catalog/raster/image.png?id=")
    assert body["stats"]["nodata"] == 65535.0
    assert body["stats"]["per_band"][0]["min"] == pytest.approx(1000.0)
    assert body["stats"]["per_band"][0]["max"] == pytest.approx(3000.0)

    if raster_render._HAS_PYPROJ:  # 缺 pyproj 时接口如实给 null，不谎报 4326
        # DAIR-426：像素已经 warp 到 4326，bbox 取自 warp 结果的 geotransform。
        assert body["reproject"] == "pixel"
        assert body["crs"] == "EPSG:32610"
        west, south, east, north = body["bbox"]
        assert west < east and south < north
        assert -130 < west < -120 and 35 < south < 45  # UTM 10N（源文件自己声明的）
        assert body["bbox"] == pytest.approx(
            list(_pyproj_bounds(dem_raster)), abs=1e-6
        )
    else:  # pragma: no cover - 开发机都装了 pyproj
        assert body["bbox"] is None and body["reproject"] is None

    first = _png(client, auth, body["png_url"])

    again = _render(client, auth, dem_raster, size=64)
    assert again["cached"] is True
    assert again["png_url"] == body["png_url"]
    assert again["elapsed_ms"] < 80  # 命中缓存只 stat + 读 json
    assert _png(client, auth, again["png_url"]) == first


def test_size_does_not_upscale_native(
    client: TestClient, auth: dict[str, str], dem_raster: Path
):
    body = _render(client, auth, dem_raster, size=2048)
    assert (body["width"], body["height"]) == (64, 40)


def test_stretch_and_ramp_produce_distinct_images(
    client: TestClient, auth: dict[str, str], dem_raster: Path
):
    stretches: dict[str, bytes] = {}
    for mode in ("minmax", "percent", "stddev"):
        body = _render(client, auth, dem_raster, size=64, stretch=mode, ramp="gray")
        stretches[mode] = _png(client, auth, body["png_url"])
    assert len(set(stretches.values())) == 3

    ramps: dict[str, bytes] = {}
    for ramp in ("gray", "terrain", "viridis"):
        body = _render(client, auth, dem_raster, size=64, ramp=ramp)
        assert body["ramp"] == ramp
        ramps[ramp] = _png(client, auth, body["png_url"])
    assert len(set(ramps.values())) == 3

    clipped = _render(
        client, auth, dem_raster, size=64, stretch="percent", percent="5,95"
    )
    assert clipped["stretch"] == "percent"
    assert clipped["png_url"] != _render(
        client, auth, dem_raster, size=64, stretch="percent", percent="2,98"
    )["png_url"]


def test_nodata_is_transparent(
    client: TestClient, auth: dict[str, str], workspace: Path
):
    """4326 快路径（DAIR-426 之后走原路径）：NoData 与掩膜为 0 的像素 alpha=0。"""
    _require_gdal()
    grid = np.full((40, 64), 1000.0, dtype=np.float32)
    grid[:10, :] = -9999.0
    raster = _write_tif(
        workspace / "input" / "nodata.tif",
        grid,
        nodata=-9999.0,
        epsg=4326,
        origin=(-125.0, 41.5),
        pixel=0.001,
    )

    body = _render(client, auth, raster, size=64)
    assert body["reproject"] == "none"
    assert body["stats"]["per_band"][0]["min"] == pytest.approx(1000.0)
    assert body["stats"]["nodata"] == -9999.0
    pixels = _rgba(_png(client, auth, body["png_url"]))
    assert (pixels[:10, :, 3] == 0).all()
    assert (pixels[10:, :, 3] == 255).all()


def test_warped_nodata_stays_transparent(
    client: TestClient, auth: dict[str, str], workspace: Path
):
    """DAIR-426：warp 到 4326 之后 NoData 仍然是 alpha=0（不是黑边）。"""
    _require_gdal()
    grid = np.full((40, 64), 1000.0, dtype=np.float32)
    grid[:12, :] = -9999.0
    raster = _write_tif(workspace / "input" / "nodata_utm.tif", grid, nodata=-9999.0)

    body = _render(client, auth, raster, size=64)
    assert body["reproject"] == "pixel"
    assert body["stats"]["nodata"] == -9999.0  # 报的是源波段的 NoData
    assert body["stats"]["per_band"][0]["min"] == pytest.approx(1000.0)
    pixels = _rgba(_png(client, auth, body["png_url"]))
    # 双线性重采样在 NoData 边界会有一两行过渡，往里留 4 行余量再断言。
    assert (pixels[:8, :, 3] == 0).all()
    inner = pixels[16:-2, 1:-1, 3]
    assert (inner == 255).all()


def test_rgb_composite_keeps_band_order(
    client: TestClient, auth: dict[str, str], workspace: Path
):
    """4326 快路径：`bands=1,2,3` 按 R,G,B 顺序合成，色带不参与。"""
    _require_gdal()
    red = np.tile(np.linspace(0.0, 255.0, 32), (20, 1))
    green = red[:, ::-1]
    blue = np.full((20, 32), 100.0)
    raster = _write_tif(
        workspace / "input" / "rgb.tif",
        np.stack([red, green, blue]),
        epsg=4326,
        origin=(-125.0, 41.5),
        pixel=0.001,
    )

    body = _render(client, auth, raster, bands="1,2,3", size=32)
    assert body["bands"] == [1, 2, 3]
    assert body["ramp"] == "rgb"  # 多波段走合成，色带不参与
    pixels = _rgba(_png(client, auth, body["png_url"]))
    assert pixels[0, 0, 0] == 0 and pixels[0, -1, 0] == 255
    assert pixels[0, 0, 1] == 255 and pixels[0, -1, 1] == 0
    assert abs(int(pixels[0, 0, 2]) - 128) <= 1  # 常量波段 → 中灰

    single = _render(client, auth, raster, bands="2", size=32)
    assert single["bands"] == [2]
    assert single["ramp"] == "gray"


# ---------------------------------------------- 像素级重投影（DAIR-426）
def test_4326_and_3857_take_the_fast_path(
    client: TestClient,
    auth: dict[str, str],
    workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """源本来就是 4326/3857 时不 warp（快路径不许退化），reproject="none"。"""
    _require_gdal()

    def boom(*args, **kwargs):  # pragma: no cover - 被调到就是回归
        raise AssertionError("4326/3857 的数据不应走 gdal.Warp")

    monkeypatch.setattr(raster_render, "_warp_to_4326", boom)
    grid = np.linspace(0.0, 1000.0, 32 * 20).reshape(20, 32).astype(np.float32)
    cases = ((4326, (-125.0, 41.5), 0.001), (3857, (-13900000.0, 5000000.0), 100.0))
    for epsg, origin, pixel in cases:
        raster = _write_tif(
            workspace / "input" / f"fast_{epsg}.tif",
            grid,
            epsg=epsg,
            origin=origin,
            pixel=pixel,
        )
        body = _render(client, auth, raster, size=32)
        assert body["reproject"] == "none"
        assert body["crs"] == f"EPSG:{epsg}"
        assert body["bbox"] is not None
        if epsg == 4326:  # 已经是 4326：四至就是源自身，不经过任何转换
            assert body["bbox"] == pytest.approx(
                [origin[0], origin[1] - 20 * pixel, origin[0] + 32 * pixel, origin[1]],
                abs=1e-8,
            )


def test_bbox_only_when_warp_is_impossible(
    client: TestClient,
    auth: dict[str, str],
    dem_raster: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """源 CRS 已知但 warp 不了（如只有 arcpy 兜底）→ bbox-only，前端据此提示。"""
    monkeypatch.setattr(raster_render, "_warp_bounds", lambda *args, **kwargs: None)
    body = _render(client, auth, dem_raster, size=64)
    assert body["reproject"] == "bbox-only"
    assert body["bbox"] == pytest.approx(list(_pyproj_bounds(dem_raster)), abs=1e-6)
    assert body["crs"] == "EPSG:32610"


def test_unknown_crs_has_no_bbox(
    client: TestClient, auth: dict[str, str], workspace: Path
):
    """认不出坐标系：不给 bbox、也不谎报 4326（reproject 为 null）。"""
    _require_gdal()
    grid = np.linspace(0.0, 1000.0, 32 * 20).reshape(20, 32).astype(np.float32)
    raster = _write_tif(
        workspace / "input" / "nocrs.tif", grid, epsg=None, origin=(0.0, 0.0), pixel=1.0
    )
    body = _render(client, auth, raster, size=32)
    assert body["bbox"] is None
    assert body["reproject"] is None
    assert body["crs"] is None


def test_cache_key_carries_src_crs_and_warp_params():
    """旧口径（只转 bbox）的图不能当成新图：键里必须分清源 CRS / 目标 / 重采样。"""
    args = (Path("dem.tif"), 1234.5, 678, [1], "minmax", (2.0, 98.0), "gray", 1024)
    utm = raster_render._cache_key(*args, "EPSG:32610")
    other = raster_render._cache_key(*args, "EPSG:3857")
    assert utm != other
    assert "src=EPSG:32610" in utm
    assert "dst=EPSG:4326" in utm
    assert "resample=bilinear" in utm


def test_source_crs_key_reads_only_the_header(dem_raster: Path):
    stat = dem_raster.stat()
    assert (
        raster_render._source_crs_key(dem_raster, stat.st_mtime, stat.st_size)
        == "EPSG:32610"
    )


# ------------------------------------------------------------------ 错误语义
def test_missing_file_is_404(
    client: TestClient, auth: dict[str, str], workspace: Path
):
    response = client.get(
        "/api/catalog/raster/image",
        params={"path": str(workspace / "input" / "nope.tif")},
        headers=auth,
    )
    assert response.status_code == 404


def test_catalog_vector_record_is_not_raster(
    workspace: Path, client: TestClient, auth: dict[str, str]
):
    """不依赖 GDAL：catalog 里已登记成矢量时直接 422，不用去试读。"""
    path = workspace / "input" / "roads.geojson"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('{"type": "FeatureCollection", "features": []}', encoding="utf-8")
    catalog = Catalog(workspace / ".gis_agent" / "catalog.db")
    catalog.upsert(DatasetRecord(path=str(path), kind="vector", name="roads"))
    catalog.close()

    response = client.get(
        "/api/catalog/raster/image", params={"path": str(path)}, headers=auth
    )
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert detail["code"] == "not_raster"
    assert detail["kind"] == "vector"


def test_non_raster_suffix_is_not_raster(
    client: TestClient, auth: dict[str, str], workspace: Path
):
    if not raster_render.backend_name():
        pytest.skip("没有 GDAL/arcpy：not_raster 只能由读取后端判定")
    path = workspace / "input" / "table.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("a,b\n1,2\n", encoding="utf-8")
    response = client.get(
        "/api/catalog/raster/image", params={"path": str(path)}, headers=auth
    )
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "not_raster"


def test_unreadable_raster_is_422(
    client: TestClient, auth: dict[str, str], workspace: Path
):
    if not raster_render.backend_name():
        pytest.skip("没有 GDAL/arcpy：raster_unreadable 只能由读取后端判定")
    path = workspace / "input" / "broken.tif"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"not a real tiff")
    response = client.get(
        "/api/catalog/raster/image", params={"path": str(path)}, headers=auth
    )
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert detail["code"] == "raster_unreadable"
    assert detail["reason"]


def test_band_index_out_of_range_is_422(
    client: TestClient, auth: dict[str, str], dem_raster: Path
):
    response = client.get(
        "/api/catalog/raster/image",
        params={"path": str(dem_raster), "bands": "1,2,3"},
        headers=auth,
    )
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "bad_bands"


def test_backend_unavailable_is_503(
    client: TestClient, auth: dict[str, str], workspace: Path, monkeypatch: pytest.MonkeyPatch
):
    """GDAL 与 arcpy 都没有时给可读的 503（复用 kernel_unavailable 那套 detail）。"""
    path = workspace / "input" / "dem.tif"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"II*\x00")
    monkeypatch.setattr(raster_render, "_gdal_cache", None)
    monkeypatch.setattr(raster_render, "_arcpy_cache", None)

    response = client.get(
        "/api/catalog/raster/image", params={"path": str(path)}, headers=auth
    )
    assert response.status_code == 503
    detail = response.json()["detail"]
    assert detail["code"] == "raster_backend_unavailable"
    assert "没有 GDAL" in detail["reason"]
    assert "giscli web" in detail["reason"]
    assert detail["suggestion"]


def test_bad_params_are_422_without_backend(
    client: TestClient, auth: dict[str, str], workspace: Path
):
    path = workspace / "input" / "x.tif"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"II*\x00")

    def call(**params) -> int:
        return client.get(
            "/api/catalog/raster/image", params={"path": str(path), **params}, headers=auth
        ).status_code

    assert call(bands="1,2") == 422
    assert call(bands="1,1") == 422
    assert call(percent="98,2") == 422
    assert call(percent="abc") == 422
    assert call(stretch="histogram") == 422
    assert call(ramp="jet") == 422
    assert call(size=4096) == 422


def test_png_route_rejects_unknown_or_bad_id(
    client: TestClient, auth: dict[str, str]
):
    missing = client.get(
        "/api/catalog/raster/image.png",
        params={"id": "0" * 32},
        headers=auth,
    )
    assert missing.status_code == 404
    bad = client.get(
        "/api/catalog/raster/image.png", params={"id": "../web_token"}, headers=auth
    )
    assert bad.status_code == 422
