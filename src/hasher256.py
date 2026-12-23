import hashlib

def hash_it(path):

    sha256 = hashlib.sha256()

    with open(path, "rb") as my_file:

        while True:
            chunk = my_file.read(4096)

            if not chunk:
                break

            sha256.update(chunk)

    return sha256.hexdigest()