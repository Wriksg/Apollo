from pysheds.grid import Grid

grid = Grid.from_raster("data/cache/fabdem/fabdem_aoi_final.tif")
dem = grid.read_raster("data/cache/fabdem/fabdem_aoi_final.tif")

pit_filled = grid.fill_pits(dem)
flooded = grid.fill_depressions(pit_filled)
inflated = grid.resolve_flats(flooded)

grid.to_raster(inflated, "data/cache/fabdem/fabdem_conditioned.tif")
print("Conditioned DEM saved to data/cache/fabdem/fabdem_conditioned.tif")
