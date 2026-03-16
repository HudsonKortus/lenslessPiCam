import argparse
import os
import subprocess
from pathlib import Path


def get_image_files(directory, prefix=None):
    """Get all image files from directory, sorted by name."""
    valid_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
    image_files = []
    
    for file in Path(directory).iterdir():
        if file.suffix.lower() in valid_extensions:
            if prefix is None or file.name.startswith(prefix):
                image_files.append(file)
    
    return sorted(image_files)


def create_video(input_dir, output_file, fps=None, duration=None, prefix=None, prefix2=None):
    """Create video from images using ffmpeg."""
    
    if prefix2:
        # Side-by-side comparison mode
        create_sidebyside_video(input_dir, output_file, fps, duration, prefix, prefix2)
    else:
        # Single video mode
        create_single_video(input_dir, output_file, fps, duration, prefix)


def create_single_video(input_dir, output_file, fps, duration, prefix):
    """Create a single video from images."""
    images = get_image_files(input_dir, prefix)
    
    if not images:
        prefix_msg = f" with prefix '{prefix}'" if prefix else ""
        raise ValueError(f"No images found in {input_dir}{prefix_msg}")
    
    num_images = len(images)
    print(f"Found {num_images} images")
    
    # Calculate FPS
    if fps is not None:
        final_fps = fps
    elif duration is not None:
        final_fps = num_images / duration
    else:
        final_fps = 30  # Default FPS
    
    print(f"Creating video at {final_fps:.2f} FPS")
    print(f"Video duration will be {num_images / final_fps:.2f} seconds")
    
    # Use concat demuxer for reliable ordering of timestamped images
    parent_dir = Path(input_dir)
    concat_file = parent_dir / 'concat_list.txt'
    
    # Create concat file with absolute paths
    with open(concat_file, 'w') as f:
        for img in images:
            # Use absolute path and escape single quotes
            img_path = str(img.absolute()).replace("'", "'\\''")
            f.write(f"file '{img_path}'\n")
            f.write(f"duration {1/final_fps}\n")
        # Add last image again for proper duration
        last_img_path = str(images[-1].absolute()).replace("'", "'\\''")
        f.write(f"file '{last_img_path}'\n")
    
    cmd = [
        'ffmpeg',
        '-y',
        '-f', 'concat',
        '-safe', '0',
        '-i', str(concat_file),
        '-c:v', 'libx264',
        '-pix_fmt', 'yuv420p',
        '-preset', 'medium',
        '-crf', '23',
        output_file
    ]
    
    print(f"Running ffmpeg command...")
    try:
        subprocess.run(cmd, check=True)
        print(f"Video created successfully: {output_file}")
    except subprocess.CalledProcessError as e:
        print(f"Error running ffmpeg: {e}")
        raise
    finally:
        # Clean up concat file
        if concat_file.exists():
            concat_file.unlink()


def create_sidebyside_video(input_dir, output_file, fps, duration, prefix1, prefix2):
    """Create a side-by-side comparison video from two sets of images."""
    images1 = get_image_files(input_dir, prefix1)
    images2 = get_image_files(input_dir, prefix2)
    
    if not images1:
        raise ValueError(f"No images found with prefix '{prefix1}'")
    if not images2:
        raise ValueError(f"No images found with prefix '{prefix2}'")
    
    # Use the minimum number of images from both sets
    num_images = min(len(images1), len(images2))
    print(f"Found {len(images1)} images with prefix '{prefix1}'")
    print(f"Found {len(images2)} images with prefix '{prefix2}'")
    print(f"Using {num_images} image pairs for side-by-side video")
    
    # Calculate FPS
    if fps is not None:
        final_fps = fps
    elif duration is not None:
        final_fps = num_images / duration
    else:
        final_fps = 30  # Default FPS
    
    print(f"Creating video at {final_fps:.2f} FPS")
    print(f"Video duration will be {num_images / final_fps:.2f} seconds")
    
    # Create concat files for both image sets
    parent_dir = Path(input_dir)
    concat_file1 = parent_dir / 'concat_list1.txt'
    concat_file2 = parent_dir / 'concat_list2.txt'
    
    with open(concat_file1, 'w') as f:
        for img in images1[:num_images]:
            img_path = str(img.absolute()).replace("'", "'\\''")
            f.write(f"file '{img_path}'\n")
            f.write(f"duration {1/final_fps}\n")
        # Add last image again for proper duration
        last_img_path = str(images1[num_images-1].absolute()).replace("'", "'\\''")
        f.write(f"file '{last_img_path}'\n")
    
    with open(concat_file2, 'w') as f:
        for img in images2[:num_images]:
            img_path = str(img.absolute()).replace("'", "'\\''")
            f.write(f"file '{img_path}'\n")
            f.write(f"duration {1/final_fps}\n")
        # Add last image again for proper duration
        last_img_path = str(images2[num_images-1].absolute()).replace("'", "'\\''")
        f.write(f"file '{last_img_path}'\n")
    
    # Create side-by-side video using ffmpeg filter
    cmd = [
        'ffmpeg',
        '-y',
        '-f', 'concat',
        '-safe', '0',
        '-i', str(concat_file1),
        '-f', 'concat',
        '-safe', '0',
        '-i', str(concat_file2),
        '-filter_complex', '[0:v][1:v]hstack=inputs=2[v]',
        '-map', '[v]',
        '-c:v', 'libx264',
        '-pix_fmt', 'yuv420p',
        '-preset', 'medium',
        '-crf', '23',
        output_file
    ]
    
    print(f"Running ffmpeg command for side-by-side video...")
    try:
        subprocess.run(cmd, check=True)
        print(f"Side-by-side video created successfully: {output_file}")
    except subprocess.CalledProcessError as e:
        print(f"Error running ffmpeg: {e}")
        raise
    finally:
        # Clean up concat files
        if concat_file1.exists():
            concat_file1.unlink()
        if concat_file2.exists():
            concat_file2.unlink()


def main():
    parser = argparse.ArgumentParser(
        description='Create a video from timestamped images using ffmpeg'
    )
    parser.add_argument(
        'input_dir',
        type=str,
        help='Directory containing timestamped images'
    )
    parser.add_argument(
        '-o', '--output',
        type=str,
        default='output.mp4',
        help='Output video filename (default: output.mp4)'
    )
    parser.add_argument(
        '-p', '--prefix',
        type=str,
        help='Only include images that start with this prefix string'
    )
    parser.add_argument(
        '--prefix2',
        type=str,
        help='Second prefix for side-by-side comparison video'
    )
    
    # Mutually exclusive group for fps or duration
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        '-f', '--fps',
        type=float,
        help='Frames per second for the output video'
    )
    group.add_argument(
        '-d', '--duration',
        type=float,
        help='Desired duration of the output video in seconds'
    )
    
    args = parser.parse_args()
    
    if not os.path.isdir(args.input_dir):
        print(f"Error: {args.input_dir} is not a valid directory")
        return
    
    if args.prefix2 and not args.prefix:
        print("Error: --prefix must be specified when using --prefix2")
        return
    
    create_video(args.input_dir, args.output, fps=args.fps, duration=args.duration, 
                 prefix=args.prefix, prefix2=args.prefix2)


if __name__ == '__main__':
    main()
