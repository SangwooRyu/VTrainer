import glob
import json

root_dir = r'E:\\Dataset\\BodyPose\\fitness_data\\Validation\\labels\\'
filename_arr = []
target_type = "맨몸 운동"
target_exercise = "푸시업"

# root_dir needs a trailing slash (i.e. /root/dir/)
for filename in glob.iglob(root_dir + '**/*.json', recursive=True):
    if filename[-8:-5] == '-3d':
        continue
    # print(filename)

    with open(filename, encoding='UTF8') as json_file:
        json_data = json.load(json_file)
        type = json_data["type_info"]["type"]
        exercise = json_data["type_info"]["exercise"]
        if type == target_type and exercise == target_exercise:
            filename_arr.append(filename)

textfile = open(target_exercise + "_val.txt", "w")
for element in filename_arr:
    textfile.write(element + "\n")
textfile.close()