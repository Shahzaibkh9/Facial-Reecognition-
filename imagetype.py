import cv2

# Load your image
img = cv2.imread("face_data/Shazy.jpg")

# Check details
print("Shape:", img.shape)
print("Data type:", img.dtype)

# Optional: show image for confirmation
cv2.imshow("Your Image", img)
cv2.waitKey(0)
cv2.destroyAllWindows()
