import zipfile

from massipipe.pipeline import export, run, setup


def _configured_context(example_dataset_dir):
    """Runtime context with the products the end-to-end test checks enabled."""
    context = setup(example_dataset_dir)
    options = context.config.massipipe_options
    options.reflectance.create = True
    options.radiance_gc.create = True
    options.radiance_gc_rgb.create = True
    options.radiance_gc.reference_image_numbers = [0, 1]
    options.mosaic.radiance_gc_rgb.create = True
    return context


def test_pipeline_end_to_end(example_dataset_dir):
    context = _configured_context(example_dataset_dir)
    run(context)

    base_filenames = context.base_filenames
    product_paths = context.product_paths

    assert len(base_filenames) == 2
    for paths in (
        product_paths.radiance,
        product_paths.radiance_rgb,
        product_paths.irradiance,
        product_paths.reflectance,
        product_paths.imu_data,
        product_paths.geo_transform,
        product_paths.radiance_gc,
        product_paths.radiance_gc_rgb,
    ):
        assert len(paths) == 2
        assert all(path.exists() for path in paths)
    assert product_paths.mosaic_rad.exists()
    assert product_paths.mosaic_rad_gc.exists()


def test_pipeline_export(example_dataset_dir):
    context = _configured_context(example_dataset_dir)
    run(context)
    export(context)

    zip_path = example_dataset_dir / "processed" / (example_dataset_dir.name + ".zip")
    assert zip_path.exists()
    with zipfile.ZipFile(zip_path) as archive:
        assert any(name.startswith("1a_radiance/") for name in archive.namelist())
