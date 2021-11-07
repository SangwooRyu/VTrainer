import json
import os
import shutil
import glob

target_exercise = 'crunch'
root_dir = 'E:/Dataset/BodyPose/fitness_data/Validation/'

# root_dir needs a trailing slash (i.e. /root/dir/)
for filename in glob.iglob(root_dir + "labels_fixed/" + target_exercise + "/" + '**/*.json', recursive=True):
    if filename[-8:-5] == '-3d':
        continue
    # sub_folder = filename.split("\\")[-3]
    sub_folder = 'original'

    with open(filename, encoding='UTF8') as json_file:
        json_data = json.load(json_file)
        frames = json_data["frames"]
        for frame in frames:
            path1 = frame["view1"]["img_key"]
            copy_file = root_dir + sub_folder + "/" + path1
            folders = copy_file.split("/")
            copy_dir = root_dir + "images/" + target_exercise + "/" + '/'.join(folders[-5:-1])
            os.makedirs(copy_dir, exist_ok=True)
            if os.path.isfile(copy_file):
                shutil.copy(copy_file, copy_dir)

            path2 = frame["view2"]["img_key"]
            copy_file = root_dir + sub_folder + "/" + path2
            folders = copy_file.split("/")
            copy_dir = root_dir + "images/" + target_exercise + "/" + '/'.join(folders[-5:-1])
            os.makedirs(copy_dir, exist_ok=True)
            if os.path.isfile(copy_file):
                shutil.copy(copy_file, copy_dir)

            path3 = frame["view3"]["img_key"]
            copy_file = root_dir + sub_folder + "/" + path3
            folders = copy_file.split("/")
            copy_dir = root_dir + "images/" + target_exercise + "/" + '/'.join(folders[-5:-1])
            os.makedirs(copy_dir, exist_ok=True)
            if os.path.isfile(copy_file):
                shutil.copy(copy_file, copy_dir)

            path4 = frame["view4"]["img_key"]
            copy_file = root_dir + sub_folder + "/" + path4
            folders = copy_file.split("/")
            copy_dir = root_dir + "images/" + target_exercise + "/" + '/'.join(folders[-5:-1])
            os.makedirs(copy_dir, exist_ok=True)
            if os.path.isfile(copy_file):
                shutil.copy(copy_file, copy_dir)

            path5 = frame["view5"]["img_key"]
            copy_file = root_dir + sub_folder + "/" + path5
            folders = copy_file.split("/")
            copy_dir = root_dir + "images/" + target_exercise + "/" + '/'.join(folders[-5:-1])
            os.makedirs(copy_dir, exist_ok=True)
            if os.path.isfile(copy_file):
                shutil.copy(copy_file, copy_dir)
        
    