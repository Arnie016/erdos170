"""Independent literal-distance check for the cap–junction construction."""
from itertools import accumulate, combinations


def ruler(r):
    gaps = [1] * r + [r + 1] + [2*r + 1] * r + [4*r + 3] * (2*r)
    gaps += [2*r + 2] * (r + 1) + [1] * r
    return list(accumulate(gaps, initial=0))


def missing(marks, x, y, z):
    assert x != y and x in marks and y in marks
    assert 0 <= z <= marks[-1] and z not in marks
    edited = sorted(set(marks).difference({x,y}) | {z})
    assert len(edited) == len(marks)-1
    distances = {v-u for u,v in combinations(edited,2)}
    return set(range(1,marks[-1]+1)).difference(distances)


def main():
    for r in range(5,81):
        marks = ruler(r)
        L, b, T, H = (r+1)*(2*r+1), 2*r+2, 2*r*(4*r+3), (3*r+1)*(4*r+3)
        assert marks[-1] == H+r
        actual = missing(marks, r, L, 5*r+3)
        prediction = {L, T+r*b+1, T+(r+1)*b+1, H-r} | {T+k*b for k in range(r+2)}
        assert len(prediction) == r+6 and actual == prediction, r
        assert actual != (prediction-{L}) and actual != (prediction | {1})
    print("PASS literal missing sets at all 76 radii from 5 to 80, with two damaged-set controls")


if __name__ == "__main__":
    main()

