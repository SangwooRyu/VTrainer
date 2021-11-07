import json
import os
import shutil

root_dir = 'E:/Dataset/BodyPose/fitness_data/Training'
target_filename = "pushup.txt"

with open(target_filename) as f:
    lines = [line.rstrip() for line in f]

for line in lines:
    cur_dirs = line.split("\\")
    keypoint_file = root_dir + "/labels/" + cur_dirs[-3] + "/" + cur_dirs[-2] + "/" + cur_dirs[-1][:-5] + "-3d.json"
    with open(line, encoding='UTF8') as json_file:
        json_data = json.load(json_file)
        frames = json_data["frames"]
        for frame in frames:
            path1 = frame["view1"]["img_key"]
            folders = path1.split("/")
            if folders[3][-1] == "-":
                folders[3] = folders[3][:-1]
                new_path = '/'.join(folders)
                frame["view1"]["img_key"] = new_path

            path2 = frame["view2"]["img_key"]
            folders = path2.split("/")
            if folders[3][-1] == "-":
                folders[3] = folders[3][:-1]
                new_path = '/'.join(folders)
                frame["view2"]["img_key"] = new_path

            path3 = frame["view3"]["img_key"]
            folders = path3.split("/")
            if folders[3][-1] == "-":
                folders[3] = folders[3][:-1]
                new_path = '/'.join(folders)
                frame["view3"]["img_key"] = new_path

            path4 = frame["view4"]["img_key"]
            folders = path4.split("/")
            if folders[3][-1] == "-":
                folders[3] = folders[3][:-1]
                new_path = '/'.join(folders)
                frame["view4"]["img_key"] = new_path

            path5 = frame["view5"]["img_key"]
            folders = path5.split("/")
            if folders[3][-1] == "-":
                folders[3] = folders[3][:-1]
                new_path = '/'.join(folders)
                frame["view5"]["img_key"] = new_path

        copy_dir = root_dir + "/labels_fixed/pushup/" + cur_dirs[-3] + "/" + cur_dirs[-2]
        os.makedirs(copy_dir, exist_ok=True)
        with open(copy_dir + "/" + cur_dirs[-1], "w", encoding='UTF-8') as json_file:
            json.dump(json_data, json_file, indent=4,  ensure_ascii=False)
        if os.path.isfile(keypoint_file):
            shutil.copy(keypoint_file, copy_dir)
