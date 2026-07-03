# Stage 1: Build the React application
FROM node:20-alpine AS build

WORKDIR /app

# Install packages
COPY package.json package-lock.json* ./
RUN npm ci

# Copy code and build production bundle
COPY . .
RUN npm run build

# Stage 2: Serve static files via Nginx
FROM nginx:1.25-alpine

# Copy compiled assets from build stage to Nginx html directory
COPY --from=build /app/dist /usr/share/nginx/html

EXPOSE 80

CMD ["nginx", "-g", "daemon off;"]
