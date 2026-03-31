from pathlib import Path
import os


def get_image_files(directory, prefix=None):
    """Get all image files from directory, sorted by name."""
    valid_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
    image_files = []
    
    for file in Path(directory).iterdir():
        if file.suffix.lower() in valid_extensions:
            if prefix is None or file.name.startswith(prefix):
                image_files.append(file)
    
    return sorted(image_files)


#take in directory of raw images and psf

#filter and normalize the psf


#select reconstructions with very sparse reconstructions
    # > 20-50 < .8 

#convolve the psf by the reconstructed image
    #see what this looks like

#subtract this image from the blended image

#feed back though admm