
cat(paste0("\nLoading settings \"", 
    basename(parent.frame(2)$ofile), "\"\n"))

voxelSize = 5 #cm
limitShare = 0.002
limitStems = 70 #percent
zScale = 2 

# quantile of intensity that is used before identifying OPTICS clusters
filterINT = 0

nr_cores_tree_detection = 0

# settings for reading in certain fields of original point cloud
selector = "xyzcitRGB0"

# clipping input point cloud to radius from origin (0 | 0)
clip.radius = 0 

# clipping input point cloud to defined distance from walking path
# (trajectory needs to share the same name as input point cloud)
clip.trajectory.distance = 0

# automatically the following vertical slices are generated: 
# 100 - 300 cm
# 120 - 140 cm (DBH slice)
# 300 - 500 cm
#  50 - 200 cm
# if you want to create additional vertical layers modify the following 
#   (the slice 100 - 300 cm will ALWAYS be created even if changed)
exportSlice.lowerLimit = 1 #m
exportSlice.upperLimit = 3 #m
