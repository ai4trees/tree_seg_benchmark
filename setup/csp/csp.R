library(lidR)
library(CspStandSegmentation)
library(argparse)

parser <- ArgumentParser(description = 'CSP')

parser$add_argument("las_file", help = "Path to input file")
parser$add_argument("base_dir", help = "Path of the base directory containing the input file (with trailing slash)")
parser$add_argument("-r", "--resolution", type = "double", default = 0.3, help = "Voxel resolution for segmentation (default: 0.3)")
parser$add_argument("-t", "--terrain_classification_threshold", type = "double", default = 0.3, help = "Terrain classification threshold (default: 0.3)")

# Parse arguments
args <- parser$parse_args()

cores <- parallel::detectCores() # number of CPU cores 

tls = lidR::readTLSLAS(paste0(args$base_dir, args$las_file))

if (!('Zref' %in% names(tls@data))) {
  print("classify ground")
  tls <- tls |>
     lidR::classify_ground(lidR::csf(class_threshold = args$terrain_classification_threshold, cloth_resolution = 0.05), last_returns = F)
}

tls@data$TerrainClassification = tls@data$Classification

# find tree positions as starting points for segmentation
map <- CspStandSegmentation::find_base_coordinates_raster(tls, zmin = 0.5, zmax = 2, q = 0.75)

# segment trees
segmented <- tls |>
  CspStandSegmentation::add_geometry(n_cores = cores) |>
  CspStandSegmentation::csp_cost_segmentation(map, args$resolution, N_cores = cores, V_w = 0.5)

terrain_indices <- which(segmented@data$TerrainClassification == 2)

segmented@data$TreeID[terrain_indices] <- 0

segmented <- segmented |> remove_lasattribute('x_vox') |> 
  remove_lasattribute('y_vox') |> 
  remove_lasattribute('z_vox') |> 
  remove_lasattribute('Linearity') |>
  remove_lasattribute('Sphericity') |>
  remove_lasattribute('Verticality') |>
  remove_lasattribute('TerrainClassification')

# validate las
# segmented <- segmented  |>  las_quantize()  |> las_update()

writeLAS(segmented, paste0(args$base_dir,"segmented.las"))
