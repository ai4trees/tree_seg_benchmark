library(lidR)
library(CspStandSegmentation)
library(argparse)

parser <- ArgumentParser(description = 'CSP')

parser$add_argument("las_file", help = "Path to input file")
parser$add_argument("base_dir", help = "Path of the base directory containing the input file (with trailing slash)")
parser$add_argument("-r", "--resolution", type = "double", default = 0.3, help = "Voxel resolution for segmentation (default: 0.3)")
parser$add_argument("-t", "--terrain_classification_threshold", type = "double", default = 0.5, help = "Terrain classification threshold (default: 0.5)")
parser$add_argument("-cs", "--chunk_size", type = "double", default = 50, help = "Width of one tile excluding the buffer (default: 50 m)")
parser$add_argument("-cb", "--chunk_buffer", type = "double", default = 10, help = "Width of the buffer of the tiles (default: 10 m)")

# Parse arguments
args <- parser$parse_args()

cores <- parallel::detectCores()/2 # number od cpu cores 

# create dir for segmentation tiles
if(!dir.exists(paste0(args$base_dir, "segmentation_tiles/"))) {
  dir.create(paste0(args$base_dir, "segmentation_tiles/"))
}

uls = lidR::readTLSLAScatalog(paste0(args$base_dir, args$las_file), select = "XYZ0", chunk_size = args$chunk_size, chunk_buffer = args$chunk_buffer)

opt_output_files(uls) <- paste0(args$base_dir,"segmentation_tiles/{ID}")
segmented <- catalog_apply(uls, function(cluster) {
  
    las <- suppressWarnings(readLAS(cluster)) # read files
    if (is.empty(las) ) return(NULL) # stop if empty
    message(str(cluster))

    las <- las |>
        lidR::classify_ground(lidR::csf(class_threshold = args$terrain_classification_threshold, cloth_resolution = 0.05), last_returns = F)

    tree_indices <- which(las$Classification != 2)
    mask <- logical(npoints(las))
    mask[tree_indices] <- TRUE

    tree_las <- filter_poi(las, mask)
    ground_las <- filter_poi(las, !mask)

    # find tree positions as starting points for segmentation
    map <- CspStandSegmentation::find_base_coordinates_raster(tree_las)

    # add the tile ID*100,000 to the TreeID to ensure unique IDs across all tiles
    map$TreeID <- map$TreeID + as.numeric(basename(cluster@save)) * 40 # 100000

    # only use seed positions within the tile+buffer and save the tile bbox to only return tree pos within the tile (excl. buffer)
    inv <- map
    invb <- map
    # the bbbox includes the buffer, the bbox excludes the buffer 
    bbox <- cluster@bbox
    bbbox <- cluster@bbbox
    inv <- inv[inv$X < bbox[1,2] & inv$X > bbox[1,1] & inv$Y < bbox[2,2] & inv$Y > bbox[2,1],]
    invb <- invb[invb$X < bbbox[1,2] & invb$X > bbbox[1,1] & invb$Y < bbbox[2,2] & invb$Y > bbbox[2,1],]
    ground_mask <- ground_las$X < bbox[1,2] & ground_las$X > bbox[1,1] & ground_las$Y < bbox[2,2] & ground_las$Y > bbox[2,1]
    ground_las <- filter_poi(ground_las, ground_mask)
    if (nrow(inv) == 0) return(NULL) # stop if no tree pos in tile found
    if (is.empty(tree_las) ) return(NULL) # stop if empty

    # Assign all points to trees
    tree_las <- tree_las |> add_geometry(n_cores = cores) |> csp_cost_segmentation(invb,args$res, N_cores = cores, V_w = 0.5)
    # las <- las |> csp_cost_segmentation(map,res, N_cores = cores, V_w = 0.5) # this is a faster version which does not make use of the geometric feature weights
    if (is.empty(tree_las)) return(NULL)

    tree_las <- tree_las |> 
        remove_lasattribute('buffer') |> 
        remove_lasattribute('x_vox') |> 
        remove_lasattribute('y_vox') |> 
        remove_lasattribute('z_vox') |> 
        remove_lasattribute('Curvature') |>
        remove_lasattribute('Planarity') |>
        remove_lasattribute('Anisotropy') |>
        remove_lasattribute('Linearity') |>
        remove_lasattribute('Sphericity') |>
        remove_lasattribute('Verticality')

    ground_las <- add_attribute(ground_las, 0, "TreeID")
    ground_las <- remove_lasattribute(ground_las, "buffer")

    common_cols <- intersect(names(tree_las@data), names(ground_las@data))
    las <- rbind(ground_las, tree_las)

    las <- las |>  filter_poi(TreeID %in% c(0,inv$TreeID)) # only return trees within the tile
    if (is.empty(las)) return(NULL) # stop if empty

  # validate las
  las <- las  |>  las_quantize()  |> las_update()
  las <- add_las_attributes(las)
  if (is.empty(las)) return(NULL)
  return(las)
}, .options = list(automerge = TRUE))

# merge segmented trees
segmented <- readTLSLAScatalog(paste0(args$base_dir,"segmentation_tiles/"), select = "xyz0", chunk_buffer = 0)
opt_merge(segmented) <- TRUE
opt_output_files(segmented) <- paste0("")
segmented <- catalog_apply(segmented, function(cluster) {
  las <- suppressWarnings(readLAS(cluster)) # read files
  if (is.empty(las) ) return(NULL) # stop if empty
  return(las)
}, .options = list(automerge = TRUE))

# write results in a single file
writeLAS(segmented, paste0(args$base_dir,"segmented.las"))