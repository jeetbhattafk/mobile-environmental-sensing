# AWS IoT Core and S3 Setup Steps

1. Create an AWS IoT Thing for the sensor node.
2. Create and download an X.509 certificate and private key.
3. Attach an IoT policy scoped to the device topic.
4. Create an S3 bucket for telemetry storage.
5. Create an IAM role allowing AWS IoT Rules to write to the S3 bucket.
6. Create an IoT Rule using `SELECT * FROM 'sensornode/+/telemetry'`.
7. Configure the S3 rule action using the date-partitioned object key.
8. Copy the AWS endpoint and certificate filenames/contents into the firmware configuration.
9. Flash the firmware and publish a test telemetry message.
10. Confirm that a JSON object appears in the S3 telemetry prefix.

Do not commit real AWS certificates, private keys, account IDs, WiFi passwords, or API keys.
